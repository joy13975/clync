"""Deploy and push tool for serverless per-owner clync-share on AWS (ADR 0006).

`deploy` runs in the owner's hosting account (share Lambda, KMS key, staging bucket,
tamper alert); `deploy-data` runs in the account that holds the database (the
db-proxy Lambda). `scope-survey`, `scope-set`, `scope-show`, `scope-test-deny`, `scope-topics`,
`scope-topics-set`, `scope-leftovers` and `scope-decide` manage the owner's share
scope, which `push` enforces before encryption. `daily-push-on` and `daily-push-off` add and remove the
owner from the daily sync's pushes, and `sync-report` prints what the last push held back. Structural rules (origin, directory, project, account) act on
whole conversations; content rules act on segments, runs of consecutive messages (`scope_topics.py`). Zero hardcoded account IDs, profiles, subnets, or hostnames: pass
environment settings via CLI flags; per-owner deployment metadata is saved locally
under `$CLYNC_DATA_HOME/cloud_<owner>.json`.
"""
from __future__ import annotations

import argparse
import base64
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "share-client"))

import clync  # noqa: E402

clync.limit_resources()  # before numpy and torch load: their thread pools are sized at load time

import numpy as np  # noqa: E402
import scope_topics  # noqa: E402
from clync_cipher import (  # noqa: E402
    ClyncCipher,
    dense_literal,
    parse_dense_literal,
)
import clync_share_client as share_client  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_HOME = Path(os.environ.get("CLYNC_DATA_HOME", Path.home() / ".local/share/clync"))
DENY_WINDOW_CHARS = 60  # text shown either side of a deny keyword match in `scope-test-deny`
DENY_SAMPLE_DEFAULT = 10
TOPIC_SAMPLE_DEFAULT = 8  # segments shown per topic by `scope-topics`
TOPIC_SAMPLE_SAVED = 5  # of those, titles kept in the saved decision for `scope-show`
LEFTOVER_LIMIT_DEFAULT = 50
EXCERPT_CHARS = 160
CHARS_PER_TOKEN = 4  # a rough figure, only for the approximate token counts printed beside characters
DECISIONS = ("include", "exclude")
# why the content rules keep a segment out of the share
BY_KEYWORD, BY_MEANING, BY_TOPIC, BY_DECISION, LEFTOVER = "keyword", "meaning", "topic", "decision", "leftover"
POSSIBLE_FALSE_NEGATIVE = {BY_KEYWORD, BY_MEANING, BY_TOPIC, LEFTOVER}  # rules that can be wrong, unlike the owner's decision
SYNC_REPORT_LIST_MAX = 50  # titles listed per section of a sync report
SYNC_REPORT_FN_TAG = "[possible false negative]"
IAM_EFFECT_ALLOW = "Allow"
ACTION_LAMBDA_INVOKE = "lambda:InvokeFunction"
ACTION_KMS_DECRYPT = "kms:Decrypt"
FULL_RANGE = (0, scope_topics.UNBOUNDED)  # every message of a unit
ACCOUNT_NOT_RECORDED = "not recorded"  # scope-survey value for an origin whose units carry no account id
LAMBDA_MEMORY_MB = 10240
LAMBDA_TIMEOUT_SECS = 900
DBPROXY_MEMORY_MB = 1024
DBPROXY_REQUIREMENT = "psycopg[binary]>=3.1"
BATCH_CHUNKS_MAX = 2500
LAMBDA_ASSUME_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}],
}
LOG_FORWARD_FILTER_PATTERN = (
    '?ERROR ?CRITICAL ?FATAL ?"\\"error\\"" ?"\\"critical\\"" ?"\\"fatal\\"" ?"Traceback (most recent call last)"'
)


def _state_path(owner: str) -> Path:
    return DATA_HOME / f"cloud_{owner}.json"


def _load_state(owner: str) -> dict[str, Any]:
    path = _state_path(owner)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    path.chmod(0o600)


def _save_state(owner: str, state: dict[str, Any]) -> None:
    _write_private_json(_state_path(owner), state)


def _scope_path(owner: str) -> Path:
    return DATA_HOME / f"share_scope_{owner}.json"


def _proposal_path(owner: str) -> Path:
    return DATA_HOME / f"share_topic_proposal_{owner}.json"


def _load_scope(owner: str) -> dict[str, Any]:
    path = _scope_path(owner)
    if not path.exists():
        raise SystemExit(
            f"no share scope for {owner!r} at {path}. Set one first: "
            f"uv run python cloud/deploy.py scope-set --owner {owner} --origin <origin> --path-prefix <dir> "
            "(see docs/share.md)"
        )
    scope = json.loads(path.read_text(encoding="utf-8"))
    # a scope written before these sections existed restricts nothing on their axes
    scope.setdefault("projects", {})
    scope.setdefault("accounts", {})
    scope.setdefault("deny_keywords", [])
    scope.setdefault("meaning_deny", [])
    scope.setdefault("conversation_decisions", {})
    scope.setdefault("segment_decisions", {})
    scope.setdefault("topics", None)  # None: no topic decision saved yet, which push refuses
    return scope


def _require_topic_decision(scope: dict[str, Any], owner: str) -> None:
    if scope["topics"] is None:
        raise SystemExit(
            f"no topic decision saved for {owner!r}. Group the conversations with "
            f"`uv run python cloud/deploy.py scope-topics --owner {owner} --topics <N>`, review the topics with "
            f"the owner, then save with `scope-topics-set --owner {owner} [--drop <id> ...]` "
            "(approve every topic to filter nothing by topic; see docs/share.md)"
        )
    if any("segments" not in t for t in scope["topics"]):
        raise SystemExit(
            f"the topic decision saved for {owner!r} was made per conversation and cannot be used on segments. "
            f"Run `uv run python cloud/deploy.py scope-topics --owner {owner} --topics <N>` again, review the topics "
            f"with the owner, and save with `scope-topics-set --owner {owner} [--drop <id> ...]` (see docs/share.md)"
        )


def _normalize_prefix(prefix: str) -> str:
    expanded = os.path.expanduser(prefix)
    if not os.path.isabs(expanded):
        raise SystemExit(f"path prefix {prefix!r} must be absolute or start with ~")
    return os.path.normpath(expanded)


def _is_under(path: str, prefix: str) -> bool:
    """True when `path` is `prefix` or inside it, matched on path components, not characters."""
    return PurePosixPath(path).is_relative_to(prefix)


def _per_origin_names(
    flag: str, noun: str, pairs: list[list[str]], origins: list[str], store: dict[str, set[str]]
) -> dict[str, list[str]]:
    """Validate (origin, name) pairs against the origins allowed and the names `store` holds for each."""
    by_origin: dict[str, set[str]] = {}
    for origin, name in pairs:
        if origin not in origins:
            raise SystemExit(f"--{flag} names origin {origin!r}, which is not an allowed --origin {sorted(set(origins))}")
        existing = store.get(origin, set())
        if not existing:
            raise SystemExit(f"origin {origin!r} records no {noun}, so --{flag} cannot restrict it")
        if name not in existing:
            raise SystemExit(f"origin {origin!r} has no {noun} {name!r}; its {noun}s are {sorted(existing)}")
        by_origin.setdefault(origin, set()).add(name)
    return {o: sorted(names) for o, names in sorted(by_origin.items())}


def _build_scope(
    origins: list[str],
    prefixes: list[str],
    projects: list[list[str]],
    accounts: list[list[str]],
    deny_keywords: list[str],
    *,
    dir_origins: set[str],
    store_projects: dict[str, set[str]],
    store_accounts: dict[str, set[str]],
) -> dict[str, Any]:
    """`projects` and `accounts` are (origin, name) pairs; `store_*` map each origin to the names the store holds."""
    if not origins:
        raise SystemExit("a scope needs at least one --origin")
    unknown = sorted(set(origins) - set(clync.RAW_SOURCES))
    if unknown:
        raise SystemExit(f"unknown origin(s) {unknown}; choose from {list(clync.RAW_SOURCES)}")
    normalized = sorted({_normalize_prefix(p) for p in prefixes})
    needing_prefix = sorted(set(origins) & dir_origins)
    if needing_prefix and not normalized:
        raise SystemExit(
            f"origin(s) {needing_prefix} carry working directories: pass --path-prefix "
            "(use / to allow every directory)"
        )
    if any(not k.strip() for k in deny_keywords):
        raise SystemExit("a --deny keyword cannot be empty: it would match every unit")
    return {
        "origins": sorted(set(origins)),
        "path_prefixes": normalized,
        "projects": _per_origin_names("project", "project", projects, origins, store_projects),
        "accounts": _per_origin_names("account", "account", accounts, origins, store_accounts),
        "deny_keywords": sorted(set(deny_keywords)),
    }


def _unit_in_scope(source: str, cwd: str | None, project_name: str | None, scope: dict[str, Any], *, account: str | None) -> bool:
    """A unit with a working directory follows the prefixes; one without follows its origin's account and project lists, if any."""
    if source not in scope["origins"]:
        return False
    if cwd is not None:
        return any(_is_under(cwd, p) for p in scope["path_prefixes"])
    allowed_accounts = scope["accounts"].get(source)
    allowed_projects = scope["projects"].get(source)
    return (allowed_accounts is None or account in allowed_accounts) and (
        allowed_projects is None or project_name in allowed_projects
    )


def _scope_unit_ids(
    units: list[dict[str, Any]],
    evidence: list[tuple[str, str, int | None]],
    scope: dict[str, Any],
    denied: set[str],
    kept_ranges: dict[str, list[scope_topics.Range]] | None = None,
) -> tuple[set[str], int]:
    """Ids of the units the scope admits, and how many insights have no verifiable source messages.

    `evidence` is (insight unit_id, source unit_id, source message index) from `dream_evidence`; `denied`
    is the units a deny rule removes whole. With `kept_ranges` (conversation id -> the message ranges of
    its segments that are pushed), a conversation is admitted only if it has one, and an insight only if
    every message it cites lies in one. An insight is admitted only when it is not denied, has sources, and
    every one of them is admitted; a source message that no longer exists makes its provenance unknown.
    """
    import dream

    admitted = {
        u["unit_id"]
        for u in units
        if u["source"] != dream.DREAM_SOURCE
        and u["unit_id"] not in denied
        and _unit_in_scope(u["source"], u["cwd"], u["project_name"], scope, account=u["org_uuid"])
        and (kept_ranges is None or kept_ranges.get(u["unit_id"]))
    }

    def cited_is_pushed(unit_id: str, idx: int) -> bool:
        if unit_id not in admitted:
            return False
        return kept_ranges is None or any(first <= idx <= last for first, last in kept_ranges[unit_id])

    sources: dict[str, list[tuple[str, int | None]]] = {}
    for insight_id, src_id, idx in evidence:
        sources.setdefault(insight_id, []).append((src_id, idx))
    unknown_provenance = 0
    for u in units:
        if u["source"] != dream.DREAM_SOURCE:
            continue
        cited = sources.get(u["unit_id"])
        if not cited or any(idx is None for _, idx in cited):
            unknown_provenance += 1
        elif all(cited_is_pushed(src, idx) for src, idx in cited) and u["unit_id"] not in denied:
            admitted.add(u["unit_id"])
    return admitted, unknown_provenance


def _read_scope_inputs(con) -> tuple[list[dict[str, Any]], list[tuple[str, str, int | None]]]:
    import dream

    units = con.execute(
        "SELECT unit_id, source, cwd, project_name, org_uuid, title, coalesce(updated_at, created_at) AS date FROM units"
    ).fetchall()
    evidence: list[tuple[str, str, int | None]] = []
    if any(u["source"] == dream.DREAM_SOURCE for u in units):
        evidence = [
            (r["unit_id"], r["src_unit_id"], r["idx"])
            for r in con.execute(
                "SELECT e.unit_id, e.src_unit_id, m.idx FROM dream_evidence e "
                "LEFT JOIN messages m ON m.unit_id = e.src_unit_id AND m.msg_id = e.src_msg_id"
            )
        ]
    return units, evidence


@dataclass
class _KeywordHits:
    whole: dict[str, str]  # unit_id -> text window, for a hit in the title or summary
    messages: dict[str, dict[int, str]]  # unit_id -> message index -> text window
    whole_keywords: dict[str, str] = field(default_factory=dict)  # unit_id -> first matching keyword
    message_keywords: dict[str, dict[int, str]] = field(default_factory=dict)  # unit_id -> msg_idx -> keyword

    def unit_ids(self) -> set[str]:
        return set(self.whole) | set(self.messages)

    def merge(self, other: _KeywordHits) -> None:
        for unit_id, window in other.whole.items():
            self.whole.setdefault(unit_id, window)
        for unit_id, kw in other.whole_keywords.items():
            self.whole_keywords.setdefault(unit_id, kw)
        for unit_id, by_idx in other.messages.items():
            self.messages.setdefault(unit_id, {}).update(by_idx)
        for unit_id, by_idx in other.message_keywords.items():
            dest = self.message_keywords.setdefault(unit_id, {})
            for idx, kw in by_idx.items():
                dest.setdefault(idx, kw)


def _keyword_hits(con, keyword: str) -> _KeywordHits:
    """Where `keyword` occurs, over exactly what push sends, with a text window around each first match.

    Case-insensitive literal substring match on the title, the summary and every message.
    """
    rows = con.execute(
        """
        WITH k AS (SELECT lower(%(kw)s::text) AS kw),
        fields AS (
            SELECT unit_id, NULL::int AS idx, 0 AS ord, title AS body FROM units
            UNION ALL SELECT unit_id, NULL, 1, summary FROM units
            UNION ALL SELECT unit_id, idx, 2, text FROM messages WHERE idx IS NOT NULL
        )
        SELECT unit_id, idx, ord, substr(body, greatest(strpos(lower(body), kw) - %(w)s, 1),
                                         %(w)s * 2 + char_length(%(kw)s::text)) AS window
        FROM fields, k WHERE strpos(lower(body), kw) > 0 ORDER BY unit_id, ord
        """,
        {"kw": keyword, "w": DENY_WINDOW_CHARS},
    ).fetchall()
    hits = _KeywordHits({}, {})
    for r in rows:
        window = " ".join(r["window"].split())
        if r["ord"] < 2:
            hits.whole.setdefault(r["unit_id"], window)
            hits.whole_keywords.setdefault(r["unit_id"], keyword)
        else:
            hits.messages.setdefault(r["unit_id"], {})[r["idx"]] = window
            hits.message_keywords.setdefault(r["unit_id"], {}).setdefault(r["idx"], keyword)
    return hits


@dataclass
class _Candidates:
    units: list[dict[str, Any]]
    evidence: list[tuple[str, str, int | None]]
    hits: _KeywordHits  # every deny keyword's matches
    keyword_denied: set[str]  # units a keyword removes whole: a hit in the title or summary, or in an insight
    allowed: set[str]  # what the allow-lists admit, insights included, before any deny rule
    kept: set[str]  # the same after the whole-unit keyword denials
    conversations: list[dict[str, Any]]  # the raw conversations in `kept`, ordered by unit id


def _scope_candidates(con, scope: dict[str, Any]) -> _Candidates:
    """The conversations the allow-lists and the whole-unit keyword denials leave, before segments are looked at."""
    import dream

    units, evidence = _read_scope_inputs(con)
    hits = _KeywordHits({}, {})
    for keyword in scope["deny_keywords"]:
        hits.merge(_keyword_hits(con, keyword))
    insight_ids = {u["unit_id"] for u in units if u["source"] == dream.DREAM_SOURCE}
    keyword_denied = set(hits.whole) | (hits.unit_ids() & insight_ids)
    allowed, _ = _scope_unit_ids(units, evidence, scope, set())
    kept, _ = _scope_unit_ids(units, evidence, scope, keyword_denied)
    conversations = sorted(
        (u for u in units if u["unit_id"] in kept and u["source"] != dream.DREAM_SOURCE), key=lambda u: u["unit_id"]
    )
    return _Candidates(units, evidence, hits, keyword_denied, allowed, kept, conversations)


@dataclass
class _Segment:
    unit_id: str
    first: int  # the segment's message range, both ends included; `last` is UNBOUNDED for the final segment
    last: int
    chars: int  # chunk text; message text for a conversation with no chunks yet
    position: int = 1  # 1-based among its conversation's segments
    of: int = 1
    vector: np.ndarray | None = None  # None until the conversation has chunks

    @property
    def id(self) -> str:
        return f"{self.unit_id}@{self.first}"

    @property
    def range(self) -> scope_topics.Range:
        return (self.first, self.last)


def _range_join(table: str, column: str) -> str:
    return (
        "JOIN unnest(%s::text[], %s::int[], %s::int[]) AS r(unit_id, lo, hi) "
        f"ON {table}.unit_id = r.unit_id AND {table}.{column} BETWEEN r.lo AND r.hi"
    )


def _range_args(ranges: dict[str, list[scope_topics.Range]]) -> tuple[list[str], list[int], list[int]]:
    rows = [(unit_id, first, last) for unit_id, rs in ranges.items() for first, last in rs]
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def _load_segments(con, conversations: list[dict[str, Any]], *, with_vectors: bool) -> list[_Segment]:
    """The segments of the conversations, in conversation then message order.

    Cut by `scope_topics.segment_starts` from each message's chunk text size. A conversation with no
    chunks yet is one segment with no vector. A segment's vector is the mean of its chunks' stored dense
    vectors, renormalised; the model is never loaded.
    """
    ids = [u["unit_id"] for u in conversations]
    sizes: dict[str, list[tuple[int, int]]] = {}
    for r in con.execute(
        "SELECT unit_id, msg_idx, sum(char_length(text))::bigint AS chars FROM chunks "
        "WHERE unit_id = ANY(%s) GROUP BY unit_id, msg_idx ORDER BY unit_id, msg_idx",
        (ids,),
    ):
        if r["msg_idx"] is None:
            raise RuntimeError(f"a chunk of {r['unit_id']!r} has no message index, so it cannot be placed in a segment")
        sizes.setdefault(r["unit_id"], []).append((r["msg_idx"], r["chars"]))
    unindexed = {
        r["unit_id"]: r["chars"]
        for r in con.execute(
            "SELECT unit_id, coalesce(sum(char_length(text)), 0)::bigint AS chars FROM messages "
            "WHERE unit_id = ANY(%s) GROUP BY unit_id",
            ([i for i in ids if i not in sizes],),
        )
    }
    segments: list[_Segment] = []
    for unit_id in ids:
        if unit_id not in sizes:
            segments.append(_Segment(unit_id, 0, scope_topics.UNBOUNDED, unindexed.get(unit_id, 0)))
            continue
        idx = [i for i, _ in sizes[unit_id]]
        ranges = scope_topics.segment_ranges(scope_topics.segment_starts(idx, [c for _, c in sizes[unit_id]]))
        for n, (first, last) in enumerate(ranges, 1):
            chars = sum(c for i, c in sizes[unit_id] if first <= i <= last)
            segments.append(_Segment(unit_id, first, last, chars, n, len(ranges)))
    if with_vectors and sizes:
        import search

        by_unit: dict[str, list[scope_topics.Range]] = {}
        for s in segments:
            if s.unit_id in sizes:
                by_unit.setdefault(s.unit_id, []).append(s.range)
        rows = con.execute(
            "SELECT r.unit_id, r.lo, avg(c.dense)::text AS dense FROM chunks c "
            f"{_range_join('c', 'msg_idx')} GROUP BY r.unit_id, r.lo",
            _range_args(by_unit),
        ).fetchall()
        vectors = np.empty((len(rows), search.DENSE_DIM))
        for n, r in enumerate(rows):
            vectors[n] = parse_dense_literal(r["dense"])
        by_key = {(r["unit_id"], r["lo"]): v for r, v in zip(rows, scope_topics.unit_vector(vectors))}
        for s in segments:
            s.vector = by_key.get((s.unit_id, s.first))
    return segments


def _keyword_segment_map(segments: list[_Segment], hits: _KeywordHits) -> dict[str, str]:
    """Segment id -> first matching deny keyword for segments holding a message with a deny keyword."""
    found: dict[str, str] = {}
    hit_indexes = {unit_id: sorted(by_idx) for unit_id, by_idx in hits.messages.items()}
    for s in segments:
        at = hit_indexes.get(s.unit_id, [])
        i = bisect_left(at, s.first)
        if i < len(at) and at[i] <= s.last:
            found[s.id] = hits.message_keywords.get(s.unit_id, {}).get(at[i], "")
    return found


def _keyword_segments(segments: list[_Segment], hits: _KeywordHits) -> set[str]:
    """Ids of the segments holding a message with a deny keyword."""
    return set(_keyword_segment_map(segments, hits))


def _meaning_hits(matrix: np.ndarray, scope: dict[str, Any]) -> np.ndarray:
    """Per row of `matrix`, whether a meaning rule's cut-off is reached."""
    hit = np.zeros(len(matrix), dtype=bool)
    for rule in scope["meaning_deny"]:
        hit |= matrix @ np.asarray(rule["vector"]) >= rule["cutoff"]
    return hit


def _meaning_match_texts(matrix: np.ndarray, scope: dict[str, Any]) -> list[str | None]:
    """Per row of `matrix`, the first matching meaning rule text, or None."""
    matched: list[str | None] = [None] * len(matrix)
    for rule in scope["meaning_deny"]:
        hits = matrix @ np.asarray(rule["vector"]) >= rule["cutoff"]
        for idx in np.flatnonzero(hits):
            if matched[idx] is None:
                matched[idx] = rule["text"]
    return matched


def _content_verdicts(
    segments: list[_Segment],
    scope: dict[str, Any],
    keyword_segments: set[str] | dict[str, str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Each segment the content rules keep out, by segment id, with the reason (a kept segment has no entry).

    A keyword or meaning rule is final. Then the owner's decision for that segment, then for its
    conversation. Then its nearest topic: dropped means out, and lying far from the topic's bulk means held
    as a leftover. A segment with no vector yet is a leftover.
    """
    topics = scope["topics"]
    kw_map = keyword_segments if isinstance(keyword_segments, dict) else {sid: "" for sid in keyword_segments}
    row = {i: n for n, i in enumerate(i for i, s in enumerate(segments) if s.vector is not None)}
    meaning_texts: list[str | None] = []
    if row:
        matrix = np.array([segments[i].vector for i in row])
        meaning_texts = _meaning_match_texts(matrix, scope)
        nearest, similarity, fits = scope_topics.assign(
            matrix, np.array([t["centroid"] for t in topics]), np.array([t["threshold"] for t in topics])
        )
    verdicts: dict[str, dict[str, Any]] = {}
    for i, seg in enumerate(segments):
        decision = scope["segment_decisions"].get(seg.id) or scope["conversation_decisions"].get(seg.unit_id)
        n = row.get(i)
        if seg.id in kw_map:
            reason = BY_KEYWORD
        elif n is not None and meaning_texts[n] is not None:
            reason = BY_MEANING
        elif decision is not None:
            reason = BY_DECISION if decision == "exclude" else None
        elif n is None or not fits[n]:
            reason = LEFTOVER
        elif not topics[nearest[n]]["approved"]:
            reason = BY_TOPIC
        else:
            reason = None
        if reason is not None:
            topic = None if n is None else topics[nearest[n]]
            verdicts[seg.id] = {
                "reason": reason,
                "topic": topic and topic["id"],
                "keyword": kw_map.get(seg.id) or None,
                "meaning_rule": None if n is None else meaning_texts[n],
                "similarity": None if n is None else float(similarity[n]),
                "fits_at": topic and topic["threshold"],
            }
    return verdicts


def _admit(
    candidates: _Candidates, scope: dict[str, Any], segments: list[_Segment], excluded: set[str], denied: set[str]
) -> tuple[dict[str, list[scope_topics.Range]], set[str], int]:
    """(message ranges to push per unit, ids of the units in scope, insights with unknown provenance).

    `excluded` is segment ids kept out; `denied` is units removed whole. An insight is pushed only when every
    message it cites lies in a pushed segment, and it carries the whole unit (0 to the end).
    """
    by_unit: dict[str, list[scope_topics.Range]] = {}
    for s in segments:
        if s.id not in excluded and s.unit_id not in denied:
            by_unit.setdefault(s.unit_id, []).append(s.range)
    kept_ranges = {u: scope_topics.merge_ranges(rs) for u, rs in by_unit.items()}
    in_scope, unknown = _scope_unit_ids(candidates.units, candidates.evidence, scope, denied, kept_ranges)
    return {u: kept_ranges.get(u, [FULL_RANGE]) for u in in_scope}, in_scope, unknown


@dataclass
class _Resolved:
    candidates: _Candidates
    segments: list[_Segment]
    verdicts: dict[str, dict[str, Any]]  # segment id -> why it is kept out
    kept_ranges: dict[str, list[scope_topics.Range]]  # per unit in scope, the message ranges to push
    in_scope: set[str]
    unknown_provenance: int
    scope: dict[str, Any] = field(default_factory=dict)


def _resolve_scope(con, scope: dict[str, Any]) -> _Resolved:
    """The full scope: allow-lists, keyword and meaning deny rules, topics, leftovers and owner decisions."""
    candidates = _scope_candidates(con, scope)
    segments = _load_segments(con, candidates.conversations, with_vectors=True)
    verdicts = _content_verdicts(segments, scope, _keyword_segment_map(segments, candidates.hits))
    kept_ranges, in_scope, unknown = _admit(candidates, scope, segments, set(verdicts), candidates.keyword_denied)
    return _Resolved(candidates, segments, verdicts, kept_ranges, in_scope, unknown, scope)


def _aggregate_directories(cwd_counts: dict[tuple[str, str], int], *, under: str | None) -> dict[str, Any]:
    """Unit counts per directory one level below `under`, or below the home directory or `/` when None.

    `cwd_counts` maps (working directory, origin) to a unit count. Home-relative paths print as `~/...`.
    """
    home = os.path.expanduser("~")
    base = _normalize_prefix(under) if under else None
    buckets: dict[str, dict[str, Any]] = {}
    for (cwd, source), n in cwd_counts.items():
        root = base or (home if _is_under(cwd, home) else "/")
        if not _is_under(cwd, root):
            continue
        first = PurePosixPath(cwd).relative_to(root).parts[:1]
        bucket = str(PurePosixPath(root, *first))
        if bucket == home or bucket.startswith(home + "/"):
            bucket = "~" + bucket[len(home) :]
        entry = buckets.setdefault(bucket, {"units": 0, "by_origin": {}})
        entry["units"] += n
        entry["by_origin"][source] = entry["by_origin"].get(source, 0) + n
    return dict(sorted(buckets.items(), key=lambda kv: -kv[1]["units"]))


def _tags_dict(extra_tags: dict[str, str], owner: str) -> dict[str, str]:
    return {**extra_tags, "Component": "clync-share", share_client.SHARE_OWNER_TAG: owner}


def _parse_tags(pairs: list[str]) -> dict[str, str]:
    tags: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--tag expects KEY=VALUE, got {pair!r}")
        tags[key] = value
    return tags


def _tags_kv(extra_tags: dict[str, str], owner: str) -> list[dict[str, str]]:
    return [{"Key": k, "Value": v} for k, v in _tags_dict(extra_tags, owner).items()]


def _share_name(owner: str) -> str:
    return f"clync-share-{owner}"


def _share_arn(region: str, account_id: str, owner: str) -> str:
    return f"arn:aws:lambda:{region}:{account_id}:function:{_share_name(owner)}"


def _dbproxy_name(owner: str) -> str:
    return f"{share_client.DBPROXY_NAME_PREFIX}{owner}"


def _dbproxy_tags(extra_tags: dict[str, str], owner: str, region: str, share_role_arn: str) -> dict[str, str]:
    """The proxy's tags: the usual ones plus the share's ARN, which a reader lists the proxies to find.

    The share Lambda lives in the account of the share role.
    """
    role = share_client.ROLE_ARN_RE.match(share_role_arn)
    if not role:
        raise SystemExit(f"--share-role-arn {share_role_arn!r} is not an IAM role ARN")
    return {
        **_tags_dict(extra_tags, owner),
        share_client.SHARE_ARN_TAG: _share_arn(region, role.group("account"), owner),
    }


def _dbproxy_arn(region: str, data_account_id: str, owner: str) -> str:
    return f"arn:aws:lambda:{region}:{data_account_id}:function:{_dbproxy_name(owner)}"


ASK_LOG_PREFIX = "asks"
SLACK_INDEX_PREFIX = f"{ASK_LOG_PREFIX}/by-slack"
PERSONA_PREFIX = "persona"
PERSONA_KEY = f"{PERSONA_PREFIX}/profile.json"
SLACK_LINK_RE = re.compile(r"/archives/([A-Z0-9]+)/p(\d{10})(\d{6})")
SLACK_PAIR_RE = re.compile(r"^([A-Z0-9]+):(\d+\.\d+)$")
VOICE_MAX_INSIGHTS = 80
VOICE_MAX_TURNS = 100
VOICE_MAX_PROMPT_CHARS = 45000
VOICE_DEFAULT_MODEL = clync.VOICE_DEFAULT_MODEL
VOICE_STANCE_HEADING = "# Stance Principles"
VOICE_GUIDE_HEADING = "# Voice Guide"

VOICE_BUILD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["stance_principles", "voice_guide"],
    "additionalProperties": False,
    "properties": {
        "stance_principles": {
            "type": "string",
            "description": "Concise bullet list (<= 2500 chars) of the owner's durable technical and decision-making principles.",
        },
        "voice_guide": {
            "type": "string",
            "description": "Concise bullet list (<= 2500 chars) of the owner's natural colleague-to-colleague writing style and register.",
        },
    },
}

VOICE_BUILD_SYSTEM = """Distill a per-owner persona profile for a colleague-facing clync-share bot from the owner's in-scope work history and optional human-facing writing samples.

CRITICAL REGISTER SEPARATION:
- Coding-agent prompts (messages the owner typed to Claude/Codex/OpenCode) are evidence of DECISION PRINCIPLES and technical priorities ONLY. They are NEVER evidence of how the owner talks to colleagues: agent prompts often use clipped imperatives, ALL-CAPS, or frustration that must NOT appear in `voice_guide`.
- `voice_guide` must describe natural, collegial human-to-human communication grounded in the human-facing samples (or, when none are supplied, clean colleague-facing English/multilingual style adapted from the owner's human-directed drafts without copying agent-command tone).

Rules for both fields:
- Plain, concise Markdown bullets (no tables, no meta-commentary about transcripts or prompts).
- Privacy: exclude all names of coworkers, customers, internal project codenames, account IDs, URLs, credentials, profanity, and personal/non-work topics. Keep every bullet general and reusable.
- `stance_principles`: 6-10 durable decision heuristics showing how this owner weighs tradeoffs, verification, scope, simplicity, and risk.
- `voice_guide`: 6-8 concrete rules covering tone, paragraph vs. bullet preference (prefer natural short paragraphs over rigid bullet lists), languages the owner writes in, phrases to avoid, and how to state a clear extrapolation when no past trace exists (as a colleague-facing bot serving teammates — never as the owner's personal assistant, never impersonating the owner, and never making commitments)."""


def _share_role_policy(owner: str, bucket: str, dbproxy_arn: str) -> dict[str, Any]:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": IAM_EFFECT_ALLOW, "Action": [ACTION_LAMBDA_INVOKE], "Resource": dbproxy_arn},
            {
                "Effect": IAM_EFFECT_ALLOW,
                "Action": ["s3:GetObject", "s3:DeleteObject"],
                "Resource": f"arn:aws:s3:::{bucket}/{owner}/*",
            },
            {
                "Effect": IAM_EFFECT_ALLOW,
                "Action": ["s3:GetObject"],
                "Resource": f"arn:aws:s3:::{bucket}/{PERSONA_PREFIX}/*",
            },
            {
                "Effect": IAM_EFFECT_ALLOW,
                "Action": ["s3:PutObject"],
                "Resource": f"arn:aws:s3:::{bucket}/{ASK_LOG_PREFIX}/*",
            },
            {
                "Effect": IAM_EFFECT_ALLOW,
                "Action": ["bedrock:InvokeModel", "bedrock:GetModelInvocationLoggingConfiguration"],
                "Resource": "*",
            },
        ],
    }


def _dbproxy_role_policy(region: str, data_account_id: str, db_resource_id: str, db_user: str) -> dict[str, Any]:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["rds-db:connect"],
                "Resource": f"arn:aws:rds-db:{region}:{data_account_id}:dbuser:{db_resource_id}/{db_user}",
            },
            {"Effect": "Allow", "Action": ["rds:DescribeDBClusters"], "Resource": "*"},
        ],
    }


def _ensure_iam_role(
    iam,
    role_name: str,
    assume_policy: dict[str, Any],
    inline_policies: dict[str, dict[str, Any]],
    managed_arns: list[str],
    tags: list[dict[str, str]],
) -> tuple[str, str]:
    try:
        role = iam.get_role(RoleName=role_name)["Role"]
        iam.update_assume_role_policy(RoleName=role_name, PolicyDocument=json.dumps(assume_policy))
        iam.tag_role(RoleName=role_name, Tags=tags)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise
        role = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(assume_policy),
            Tags=tags,
        )["Role"]
        time.sleep(8)
    for arn in managed_arns:
        iam.attach_role_policy(RoleName=role_name, PolicyArn=arn)
    for pol_name, doc in inline_policies.items():
        iam.put_role_policy(RoleName=role_name, PolicyName=pol_name, PolicyDocument=json.dumps(doc))
    return role["Arn"], role["RoleId"]


def _build_kms_policy(
    account_id: str,
    owner_user_ids: list[str],
    lambda_role_arn: str,
    lambda_role_id: str,
    owner_role_arns: list[str],
    owner: str,
    push_user_arn: str,
) -> dict[str, Any]:
    """Per-owner KMS key policy with NO account-root statement.

    Admin/policy edits require the owner's own SSO `aws:userid`; decryption is
    restricted to the owner's SSO `aws:userid` and the owner's Lambda role. The push-only
    user may decrypt the data key alone, because a push encrypts with it.
    """
    owner_principals = sorted(set(owner_role_arns))
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "OwnerAdminOnly",
                "Effect": IAM_EFFECT_ALLOW,
                "Principal": {"AWS": owner_principals},
                "Action": "kms:*",
                "Resource": "*",
                "Condition": {"StringEquals": {"aws:userid": owner_user_ids}},
            },
            {
                "Sid": "OwnerLambdaDecryptOnly",
                "Effect": IAM_EFFECT_ALLOW,
                "Principal": {"AWS": lambda_role_arn},
                "Action": [ACTION_KMS_DECRYPT, "kms:DescribeKey"],
                "Resource": "*",
                "Condition": {"StringLike": {"aws:userid": f"{lambda_role_id}:*"}},
            },
            {
                "Sid": "PushUserDataKeyDecryptOnly",
                "Effect": IAM_EFFECT_ALLOW,
                "Principal": {"AWS": push_user_arn},
                "Action": ACTION_KMS_DECRYPT,
                "Resource": "*",
                "Condition": {"StringEquals": {"kms:EncryptionContext:clync_owner": owner}},
            },
        ],
    }


def _push_user_id(iam, push_user_arn: str, account_id: str) -> str:
    """The `aws:userid` of the push-only IAM user, which must already exist in the hosting account."""
    _, _, service, _, user_account, resource = push_user_arn.split(":", 5)
    kind, _, path_and_name = resource.partition("/")
    if service != "iam" or kind != "user":
        raise SystemExit(f"--push-user-arn must name an IAM user (arn:aws:iam::<account>:user/<name>), got {push_user_arn!r}")
    if user_account != account_id:
        raise SystemExit(f"--push-user-arn must be in the hosting account {account_id}, got account {user_account}")
    user = iam.get_user(UserName=path_and_name.rpartition("/")[2])["User"]
    if user["Arn"] != push_user_arn:
        raise SystemExit(f"IAM has {user['Arn']} under that name, not {push_user_arn}")
    return user["UserId"]


def _ensure_kms_key(
    kms,
    owner: str,
    account_id: str,
    owner_user_ids: list[str],
    owner_role_arns: list[str],
    push_user_arn: str,
    lambda_role_arn: str,
    lambda_role_id: str,
    extra_tags: dict[str, str],
) -> tuple[str, str]:
    alias_name = f"alias/clync-share-{owner}"
    policy = _build_kms_policy(
        account_id, owner_user_ids, lambda_role_arn, lambda_role_id, owner_role_arns, owner, push_user_arn
    )
    key_id = None
    try:
        aliases = kms.list_aliases()["Aliases"]
        for a in aliases:
            if a.get("AliasName") == alias_name and a.get("TargetKeyId"):
                key_id = a["TargetKeyId"]
                break
    except ClientError:
        key_id = None

    if key_id:
        meta = kms.describe_key(KeyId=key_id)["KeyMetadata"]
        key_arn = meta["Arn"]
        kms.put_key_policy(KeyId=key_id, PolicyName="default", Policy=json.dumps(policy))
        kms.tag_resource(
            KeyId=key_id,
            Tags=[{"TagKey": k, "TagValue": v} for k, v in _tags_dict(extra_tags, owner).items()],
        )
        return key_id, key_arn

    created = kms.create_key(
        Description=f"clync-share per-owner encryption key for {owner}",
        Policy=json.dumps(policy),
        Tags=[{"TagKey": k, "TagValue": v} for k, v in _tags_dict(extra_tags, owner).items()],
    )["KeyMetadata"]
    key_id = created["KeyId"]
    kms.create_alias(AliasName=alias_name, TargetKeyId=key_id)
    return key_id, created["Arn"]


def _ensure_staging_bucket(s3, bucket: str, region: str, extra_tags: dict[str, str], owner: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )
    s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]
        },
    )
    s3.put_bucket_lifecycle_configuration(
        Bucket=bucket,
        LifecycleConfiguration={
            "Rules": [
                {
                    "ID": "expire-clync-staging-1d",
                    "Status": "Enabled",
                    "Filter": {"Prefix": f"{owner}/"},
                    "Expiration": {"Days": 1},
                }
            ]
        },
    )
    s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": _tags_kv(extra_tags, owner)})


def _ensure_security_group(ec2, vpc_id: str, name: str, rds_sg_id: str, extra_tags: dict[str, str], owner: str) -> str:
    found = ec2.describe_security_groups(
        Filters=[{"Name": "vpc-id", "Values": [vpc_id]}, {"Name": "group-name", "Values": [name]}]
    )["SecurityGroups"]
    if found:
        sg_id = found[0]["GroupId"]
    else:
        sg_id = ec2.create_security_group(
            GroupName=name,
            Description=f"clync-share Lambda egress SG for {owner}",
            VpcId=vpc_id,
            TagSpecifications=[{"ResourceType": "security-group", "Tags": _tags_kv(extra_tags, owner)}],
        )["GroupId"]
    ec2.create_tags(Resources=[sg_id], Tags=_tags_kv(extra_tags, owner))
    if rds_sg_id:
        try:
            ec2.authorize_security_group_ingress(
                GroupId=rds_sg_id,
                IpPermissions=[
                    {
                        "IpProtocol": "tcp",
                        "FromPort": 5432,
                        "ToPort": 5432,
                        "UserIdGroupPairs": [{"GroupId": sg_id, "Description": f"Postgres 5432 from {name}"}],
                    }
                ],
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "InvalidPermission.Duplicate":
                raise
    return sg_id


def _ensure_ecr_image(
    ecr,
    region: str,
    account_id: str,
    repo_name: str,
    model_onnx: Path,
    tokenizer_json: Path,
    extra_tags: dict[str, str],
    owner: str,
    *,
    skip_build: bool = False,
) -> str:
    try:
        repo = ecr.describe_repositories(repositoryNames=[repo_name])["repositories"][0]
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "RepositoryNotFoundException":
            raise
        repo = ecr.create_repository(
            repositoryName=repo_name,
            imageScanningConfiguration={"scanOnPush": False},
            tags=_tags_kv(extra_tags, owner),
        )["repository"]
    ecr.tag_resource(resourceArn=repo["repositoryArn"], tags=_tags_kv(extra_tags, owner))
    image_uri = f"{account_id}.dkr.ecr.{region}.amazonaws.com/{repo_name}:latest"
    if skip_build:
        return image_uri

    if not model_onnx.exists() or not tokenizer_json.exists():
        raise FileNotFoundError(
            f"missing ONNX artifacts ({model_onnx}, {tokenizer_json}); run experiments/lambda_embed_bench/prepare_and_parity.py first"
        )

    auth = ecr.get_authorization_token()["authorizationData"][0]
    user, passwd = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    registry = auth["proxyEndpoint"]
    subprocess.run(["docker", "login", "--username", user, "--password-stdin", registry], input=passwd, text=True, check=True)

    build_root = DATA_HOME / "bench" / "clync_share_docker_build"
    if build_root.exists():
        shutil.rmtree(build_root)
    (build_root / "model").mkdir(parents=True)
    shutil.copy2(HERE / "Dockerfile", build_root / "Dockerfile")
    shutil.copy2(HERE / "handler.py", build_root / "handler.py")
    shutil.copy2(ROOT / "clync_cipher.py", build_root / "clync_cipher.py")
    shutil.copy2(model_onnx, build_root / "model" / "bge_m3_int8_dense_sparse.onnx")
    shutil.copy2(tokenizer_json, build_root / "model" / "tokenizer.json")
    try:
        subprocess.run(
            ["docker", "build", "--platform", "linux/arm64", "--provenance=false", "-t", image_uri, str(build_root)],
            check=True,
        )
        subprocess.run(["docker", "push", image_uri], check=True)
    finally:
        shutil.rmtree(build_root, ignore_errors=True)
    return image_uri


def _wait_lambda_ready(lam, fn_name: str) -> dict[str, Any]:
    for _ in range(90):
        cfg = lam.get_function_configuration(FunctionName=fn_name)
        state = cfg.get("State", "Active")
        upd = cfg.get("LastUpdateStatus", "Successful")
        if state == "Active" and upd == "Successful":
            return cfg
        if state == "Failed" or upd == "Failed":
            raise RuntimeError(f"Lambda {fn_name} failed: {cfg.get('StateReason') or cfg.get('LastUpdateStatusReason')}")
        time.sleep(2)
    raise TimeoutError(f"Lambda {fn_name} did not become Active")


def _ensure_lambda(
    lam, fn_name: str, *, code: dict[str, Any], config: dict[str, Any], tags: dict[str, str]
) -> dict[str, Any]:
    """Create or update an arm64 Lambda. `code` is {"ImageUri": ...} or {"ZipFile": ...}."""
    try:
        lam.get_function(FunctionName=fn_name)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        lam.create_function(
            FunctionName=fn_name,
            PackageType="Image" if "ImageUri" in code else "Zip",
            Code=code,
            Architectures=["arm64"],
            Tags=tags,
            **config,
        )
        return _wait_lambda_ready(lam, fn_name)
    lam.update_function_code(FunctionName=fn_name, **code)
    _wait_lambda_ready(lam, fn_name)
    lam.update_function_configuration(FunctionName=fn_name, **config)
    cfg = _wait_lambda_ready(lam, fn_name)
    lam.tag_resource(Resource=cfg["FunctionArn"], Tags=tags)
    return cfg


def _ensure_log_group(logs, name: str, extra_tags: dict[str, str], owner: str, log_forwarder_arn: str | None) -> None:
    try:
        logs.create_log_group(logGroupName=name, tags=_tags_dict(extra_tags, owner))
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceAlreadyExistsException":
            raise
        logs.tag_resource(
            resourceArn=logs.describe_log_groups(logGroupNamePrefix=name)["logGroups"][0]["arn"].rstrip(":*"),
            tags=_tags_dict(extra_tags, owner),
        )
    logs.put_retention_policy(logGroupName=name, retentionInDays=90)
    if log_forwarder_arn:
        # Update an existing filter to this destination in place: a second one forwards every line twice.
        existing = [
            f["filterName"]
            for f in logs.describe_subscription_filters(logGroupName=name)["subscriptionFilters"]
            if f["destinationArn"] == log_forwarder_arn
        ]
        logs.put_subscription_filter(
            logGroupName=name,
            filterName=existing[0] if existing else "clync-share-forward",
            filterPattern=LOG_FORWARD_FILTER_PATTERN,
            destinationArn=log_forwarder_arn,
        )


def _arn_account(arn: str | None) -> str:
    parts = (arn or "").split(":")
    return parts[4] if len(parts) > 4 else ""


def _should_drop_hnsw(*, full: bool, limit_units: int | None, pushed_units: dict[str, str], pending_count: int) -> bool:
    """Drop HNSW indexes before bulk ingest on a full push or an empty-watermark initial push."""
    return (full or not pushed_units) and not limit_units and pending_count >= 200


def _deploy_tamper_alert(
    session: boto3.Session,
    *,
    owner: str,
    account_id: str,
    region: str,
    extra_tags: dict[str, str],
    env_label: str,
    kms_key_id: str,
    main_lambda_name: str,
    main_lambda_role_arn: str,
    owner_user_ids: list[str],
    push_user_id: str,
    log_forwarder_arn: str | None,
) -> dict[str, str]:
    iam = session.client("iam")
    lam = session.client("lambda")
    events = session.client("events")
    logs = session.client("logs")

    alert_fn_name = f"clync-tamper-alert-{owner}"
    alert_role_name = f"clync-tamper-alert-{owner}-role"
    rule_name = f"clync-tamper-watch-{owner}"
    log_group = f"/aws/lambda/{alert_fn_name}"

    cross_account_forwarder = bool(log_forwarder_arn and _arn_account(log_forwarder_arn) != account_id)
    _ensure_log_group(logs, log_group, extra_tags, owner, None if cross_account_forwarder else log_forwarder_arn)
    alert_inline: dict[str, dict[str, Any]] = {}
    if cross_account_forwarder:
        alert_inline["clync-tamper-alert-forward"] = {
            "Version": "2012-10-17",
            "Statement": [{"Effect": "Allow", "Action": "lambda:InvokeFunction", "Resource": log_forwarder_arn}],
        }
    role_arn, _ = _ensure_iam_role(
        iam,
        alert_role_name,
        LAMBDA_ASSUME_POLICY,
        alert_inline,
        ["arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"],
        _tags_kv(extra_tags, owner),
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(HERE / "tamper_alert.py", arcname="tamper_alert.py")
    zip_bytes = buf.getvalue()

    env_vars = {
        "CLYNC_OWNER": owner,
        "CLYNC_ENV_LABEL": env_label,
        "CLYNC_KMS_KEY_ID": kms_key_id,
        "CLYNC_LAMBDA_ROLE_ARN": main_lambda_role_arn,
        "CLYNC_OWNER_USER_IDS": ",".join(owner_user_ids),
        "CLYNC_PUSH_USER_IDS": push_user_id,
        "CLYNC_WATCHED_LAMBDA_NAME": main_lambda_name,
        "CLYNC_WATCHED_RULE_NAME": rule_name,
        "CLYNC_WATCHED_LOG_GROUP": log_group,
        "CLYNC_ALERT_FORWARDER_ARN": log_forwarder_arn if cross_account_forwarder else "",
    }
    cfg = _ensure_lambda(
        lam,
        alert_fn_name,
        code={"ZipFile": zip_bytes},
        config={
            "Runtime": "python3.12",
            "Handler": "tamper_alert.lambda_handler",
            "Role": role_arn,
            "Timeout": 15,
            "MemorySize": 256,
            "Environment": {"Variables": env_vars},
        },
        tags=_tags_dict(extra_tags, owner),
    )

    pattern = {
        "detail-type": ["AWS API Call via CloudTrail"],
        "detail": {
            "eventName": [
                "Decrypt",
                "PutKeyPolicy",
                "ScheduleKeyDeletion",
                "DisableKey",
                "UpdateFunctionCode20150331v2",
                "UpdateFunctionConfiguration20150331v2",
                "PutFunctionCodeSigningConfig",
                "DisableRule",
                "DeleteRule",
                "RemoveTargets",
                "PutRule",
                "DeleteSubscriptionFilter",
                "PutModelInvocationLoggingConfiguration",
            ]
        },
    }
    rule_arn = events.put_rule(
        Name=rule_name,
        EventPattern=json.dumps(pattern),
        State="ENABLED",
        Description=f"CloudTrail tamper watch for clync-share owner {owner}",
        Tags=_tags_kv(extra_tags, owner),
    )["RuleArn"]
    try:
        lam.add_permission(
            FunctionName=alert_fn_name,
            StatementId="AllowEventBridgeTamperWatch",
            Action="lambda:InvokeFunction",
            Principal="events.amazonaws.com",
            SourceArn=rule_arn,
        )
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceConflictException":
            raise
    events.put_targets(Rule=rule_name, Targets=[{"Id": "tamper-alert-lambda", "Arn": cfg["FunctionArn"]}])
    return {"alert_lambda_arn": cfg["FunctionArn"], "alert_rule_arn": rule_arn, "alert_log_group": log_group}


ASKER_INVOKE_STATEMENT = "AllowAskerAccountInvoke"


def _allow_asker_account_to_invoke(lam, fn_name: str, asker_account_id: str, hosting_account_id: str) -> None:
    """Let the asker account invoke the share Lambda across accounts, and no other account.

    A statement left by an earlier deploy for a different asker account is replaced. The handler's own
    account and role check is the real gate; this statement only lets the call reach it. An asker account
    that is the hosting account needs no statement.
    """
    wanted = None if asker_account_id == hosting_account_id else {"AWS": f"arn:aws:iam::{asker_account_id}:root"}
    try:
        existing = json.loads(lam.get_policy(FunctionName=fn_name)["Policy"])["Statement"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        existing = []
    current = next((st for st in existing if st["Sid"] == ASKER_INVOKE_STATEMENT), None)
    if current is not None and current["Principal"] == wanted:
        return
    if current is not None:
        lam.remove_permission(FunctionName=fn_name, StatementId=ASKER_INVOKE_STATEMENT)
    if wanted is not None:
        lam.add_permission(
            FunctionName=fn_name,
            StatementId=ASKER_INVOKE_STATEMENT,
            Action=ACTION_LAMBDA_INVOKE,
            Principal=asker_account_id,
        )


def cmd_deploy(args: argparse.Namespace) -> int:
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    account_id = session.client("sts").get_caller_identity()["Account"]
    iam = session.client("iam")
    kms = session.client("kms")
    s3 = session.client("s3")
    ecr = session.client("ecr")
    lam = session.client("lambda")
    logs = session.client("logs")

    owner = args.owner
    extra_tags = _parse_tags(args.tags)
    fn_name = _share_name(owner)
    role_name = f"{fn_name}-role"
    repo_name = fn_name
    bucket = args.staging_bucket or f"clync-share-staging-{account_id}-{args.region}"
    dbproxy_arn = _dbproxy_arn(args.region, args.data_account_id, owner)

    owner_user_ids = [x.strip() for x in args.owner_user_ids.split(",") if x.strip()]
    owner_role_arns = [x.strip() for x in args.owner_role_arns.split(",") if x.strip()]
    allowed_role_prefixes = [x.strip() for x in args.allowed_role_prefixes.split(",") if x.strip()]
    push_user_id = _push_user_id(iam, args.push_user_arn, account_id)

    print(f"[1/6] Staging bucket {bucket} (tags={_tags_dict(extra_tags, owner)})...")
    _ensure_staging_bucket(s3, bucket, args.region, extra_tags, owner)

    print(f"[2/6] IAM role {role_name} (invoke {dbproxy_arn})...")
    role_arn, role_id = _ensure_iam_role(
        iam,
        role_name,
        LAMBDA_ASSUME_POLICY,
        {"clync-share-runtime": _share_role_policy(owner, bucket, dbproxy_arn)},
        ["arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"],
        _tags_kv(extra_tags, owner),
    )

    print(f"[3/6] Per-owner KMS CMK alias/clync-share-{owner} (no account-root statement)...")
    key_id, key_arn = _ensure_kms_key(
        kms, owner, account_id, owner_user_ids, owner_role_arns, args.push_user_arn, role_arn, role_id, extra_tags
    )
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="clync-share-kms-decrypt",
        PolicyDocument=json.dumps(
            {
                "Version": "2012-10-17",
                "Statement": [{"Effect": IAM_EFFECT_ALLOW, "Action": [ACTION_KMS_DECRYPT, "kms:DescribeKey"], "Resource": key_arn}],
            }
        ),
    )

    state = _load_state(owner)
    if state.get("account_id") not in (None, account_id):
        for stale in ("pushed_units", "pushed_ranges", "last_push_at", "held_leftovers"):
            state.pop(stale, None)
    data_key_ct_b64 = state.get("data_key_ct_b64")
    if not data_key_ct_b64 or state.get("kms_key_id") != key_id:
        dk = kms.generate_data_key(KeyId=key_id, KeySpec="AES_256", EncryptionContext={"clync_owner": owner})
        data_key_ct_b64 = base64.b64encode(dk["CiphertextBlob"]).decode("ascii")

    print(f"[4/6] ECR container image {repo_name}:latest...")
    image_uri = _ensure_ecr_image(
        ecr,
        args.region,
        account_id,
        repo_name,
        Path(args.model_onnx).expanduser(),
        Path(args.tokenizer_json).expanduser(),
        extra_tags,
        owner,
        skip_build=args.skip_image_build,
    )

    print(f"[5/6] Container Lambda {fn_name} ({LAMBDA_MEMORY_MB} MB, arm64)...")
    same_account_forwarder = args.log_forwarder_arn if _arn_account(args.log_forwarder_arn) == account_id else None
    _ensure_log_group(logs, f"/aws/lambda/{fn_name}", extra_tags, owner, same_account_forwarder)
    env_vars = {
        "CLYNC_OWNER": owner,
        "CLYNC_ASKER_ACCOUNT_ID": args.asker_account_id,
        "CLYNC_OWNER_USER_IDS": ",".join(owner_user_ids),
        "CLYNC_PUSH_USER_IDS": push_user_id,
        "CLYNC_ALLOWED_ROLE_PREFIXES": ",".join(allowed_role_prefixes),
        "CLYNC_SLACK_ROLE_PREFIX": state.get("slack_role_prefix", ""),
        "CLYNC_ENABLE_SHARE_MCP": "true" if not args.disable_share else "false",
        "CLYNC_ENABLE_OWNER_MCP": "true" if not args.disable_owner else "false",
        "CLYNC_DATA_KEY_CT_B64": data_key_ct_b64,
        "CLYNC_KMS_KEY_ID": key_arn,
        "CLYNC_STAGING_BUCKET": bucket,
        "CLYNC_BEDROCK_REGION": args.bedrock_region,
        "CLYNC_BEDROCK_MODEL_ID": args.bedrock_model_id,
        "CLYNC_DBPROXY_ARN": dbproxy_arn,
    }
    cfg = _ensure_lambda(
        lam,
        fn_name,
        code={"ImageUri": image_uri},
        config={
            "Role": role_arn,
            "Timeout": LAMBDA_TIMEOUT_SECS,
            "MemorySize": LAMBDA_MEMORY_MB,
            "Environment": {"Variables": env_vars},
        },
        tags=_tags_dict(extra_tags, owner),
    )

    _allow_asker_account_to_invoke(lam, fn_name, args.asker_account_id, account_id)

    print("[6/6] EventBridge tamper-alert Lambda & rule...")
    alert_info = _deploy_tamper_alert(
        session,
        owner=owner,
        account_id=account_id,
        region=args.region,
        extra_tags=extra_tags,
        env_label=args.env_label,
        kms_key_id=key_id,
        main_lambda_name=fn_name,
        main_lambda_role_arn=role_arn,
        owner_user_ids=owner_user_ids,
        push_user_id=push_user_id,
        log_forwarder_arn=args.log_forwarder_arn,
    )

    state.update(
        {
            "owner": owner,
            "account_id": account_id,
            "data_account_id": args.data_account_id,
            "asker_account_id": args.asker_account_id,
            "region": args.region,
            "extra_tags": extra_tags,
            "lambda_arn": cfg["FunctionArn"],
            "lambda_name": fn_name,
            "lambda_role_arn": role_arn,
            "dbproxy_arn": dbproxy_arn,
            "ecr_uri": image_uri,
            "kms_key_id": key_id,
            "kms_key_arn": key_arn,
            "push_user_arn": args.push_user_arn,
            "data_key_ct_b64": data_key_ct_b64,
            "staging_bucket": bucket,
            "bedrock_region": args.bedrock_region,
            "bedrock_model_id": args.bedrock_model_id,
            **alert_info,
            "deployed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    _save_state(owner, state)
    print(
        json.dumps(
            {"lambda_arn": cfg["FunctionArn"], "share_role_arn": role_arn, "kms_key_arn": key_arn, **alert_info},
            indent=2,
        )
    )
    print(f"Pass --share-role-arn {role_arn} to deploy-data in the data account.")
    return 0


SLACK_BOT_TIMEOUT_SECS = 150
SLACK_BOT_MEMORY_MB = 256
SLACK_DEFAULT_SUFFIX = "Bot"


def _slack_fn_name(owner: str) -> str:
    return f"clync-share-slack-{owner}"


def _slack_role_prefix(account_id: str, owner: str) -> str:
    return f"arn:aws:sts::{account_id}:assumed-role/{_slack_fn_name(owner)}-role/"


def _ensure_function_url(lam, fn_name: str) -> str:
    """Create or fetch an unauthenticated Lambda Function URL (Slack signature verifies every call)."""
    try:
        url = lam.get_function_url_config(FunctionName=fn_name)["FunctionUrl"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        url = lam.create_function_url_config(FunctionName=fn_name, AuthType="NONE")["FunctionUrl"]
    for sid, action, extra in (
        ("AllowFunctionUrlPublic", "lambda:InvokeFunctionUrl", {"FunctionUrlAuthType": "NONE"}),
        ("AllowFunctionUrlInvoke", ACTION_LAMBDA_INVOKE, {"InvokedViaFunctionUrl": True}),
    ):
        try:
            lam.add_permission(FunctionName=fn_name, StatementId=sid, Action=action, Principal="*", **extra)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ResourceConflictException":
                raise
    return url


SLACK_BOT_CRYPTO_REQUIREMENT = "cryptography==44.0.2"


def _build_slack_bot_zip() -> bytes:
    """Slack bot Lambda zip: slack_bot.py plus cryptography for GitHub App RS256 JWT signing."""
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp)
        subprocess.run(
            [
                "uv", "pip", "install", "--target", str(pkg),
                "--python-platform", "aarch64-manylinux2014", "--python-version", "3.12",
                SLACK_BOT_CRYPTO_REQUIREMENT,
            ],
            check=True,
        )
        shutil.copy2(HERE / "slack_bot.py", pkg / "slack_bot.py")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(pkg.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.name != ".lock":
                    zf.write(path, arcname=path.relative_to(pkg).as_posix())
        return buf.getvalue()


GITHUB_KEY_S3_KEY = "secrets/github-app-key.pem"


def _store_github_key_s3(s3, bucket: str, pem_text: str) -> tuple[str, str]:
    """Store the owner's GitHub App private key PEM in their private S3 bucket (SSE-AES256)."""
    s3.put_object(
        Bucket=bucket,
        Key=GITHUB_KEY_S3_KEY,
        Body=pem_text.encode("utf-8"),
        ContentType="application/x-pem-file",
        ServerSideEncryption="AES256",
    )
    return f"s3://{bucket}/{GITHUB_KEY_S3_KEY}", f"arn:aws:s3:::{bucket}/{GITHUB_KEY_S3_KEY}"


def cmd_deploy_slack(args: argparse.Namespace) -> int:
    """Deploy the owner's Slack Twin Mind webhook Lambda and wire ask-only access into their share Lambda."""
    import slack_bot

    owner = args.owner
    state = _load_state(owner)
    for req in ("account_id", "region", "lambda_arn", "lambda_name"):
        if not state.get(req):
            raise SystemExit(f"owner {owner!r} is missing {req!r} in {_state_path(owner)}: run `deploy` first")

    profile = args.profile or share_client.resolve_profile_for_account(state["account_id"])
    region = state["region"]
    account_id = state["account_id"]
    extra_tags = dict(state.get("extra_tags") or {})
    session = boto3.Session(profile_name=profile, region_name=region)
    actual_account = session.client("sts").get_caller_identity()["Account"]
    if actual_account != account_id:
        raise SystemExit(f"profile {profile!r} is in account {actual_account}, expected hosting account {account_id}")

    iam = session.client("iam")
    lam = session.client("lambda")
    logs = session.client("logs")
    s3 = session.client("s3")

    slack_fn = _slack_fn_name(owner)
    slack_role_name = f"{slack_fn}-role"
    slack_fn_arn = f"arn:aws:lambda:{region}:{account_id}:function:{slack_fn}"
    slack_role_prefix = _slack_role_prefix(account_id, owner)

    existing_env: dict[str, str] = {}
    try:
        existing_env = dict(lam.get_function_configuration(FunctionName=slack_fn).get("Environment", {}).get("Variables", {}))
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise

    gh_app_id = (getattr(args, "github_app_id", "") or existing_env.get("CLYNC_GITHUB_APP_ID", "")).strip()
    gh_allowed = (
        getattr(args, "github_allowed_owners", "") or existing_env.get("CLYNC_GITHUB_ALLOWED_OWNERS", "")
    ).strip()
    gh_key_s3_uri = existing_env.get("CLYNC_GITHUB_PRIVATE_KEY_S3_URI", "").strip()
    gh_key_obj_arn = ""
    if gh_key_s3_uri.startswith("s3://"):
        bkt, _, k = gh_key_s3_uri[5:].partition("/")
        if bkt and k:
            gh_key_obj_arn = f"arn:aws:s3:::{bkt}/{k}"
    gh_key_file = (getattr(args, "github_private_key_file", "") or "").strip()
    if gh_key_file:
        bucket = state.get("staging_bucket") or ""
        if not bucket:
            raise SystemExit(f"owner {owner!r} is missing 'staging_bucket' in {_state_path(owner)}")
        pem_text = Path(gh_key_file).expanduser().read_text(encoding="utf-8").strip()
        gh_key_s3_uri, gh_key_obj_arn = _store_github_key_s3(s3, bucket, pem_text)

    role_policies: dict[str, dict[str, Any]] = {
        "clync-slack-invoke": {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": IAM_EFFECT_ALLOW,
                    "Action": ACTION_LAMBDA_INVOKE,
                    "Resource": [state["lambda_arn"], slack_fn_arn],
                }
            ],
        }
    }
    if gh_key_obj_arn:
        role_policies["clync-slack-github-key"] = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": IAM_EFFECT_ALLOW,
                    "Action": ["s3:GetObject"],
                    "Resource": gh_key_obj_arn,
                }
            ],
        }
    role_arn, _ = _ensure_iam_role(
        iam,
        slack_role_name,
        LAMBDA_ASSUME_POLICY,
        role_policies,
        ["arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"],
        _tags_kv(extra_tags, owner),
    )

    signing_secret = (
        (os.environ.get(args.signing_secret_env, "") if args.signing_secret_env else "")
        or args.signing_secret
        or existing_env.get("CLYNC_SLACK_SIGNING_SECRET", "")
    ).strip()
    bot_token = (
        (os.environ.get(args.bot_token_env, "") if args.bot_token_env else "")
        or args.bot_token
        or existing_env.get("CLYNC_SLACK_BOT_TOKEN", "")
    ).strip()
    if not signing_secret:
        raise SystemExit("pass --signing-secret or --signing-secret-env (not yet stored on the Slack Lambda)")

    bot_user_id = args.bot_user_id or existing_env.get("CLYNC_SLACK_BOT_USER_ID", "")
    bot_id = args.bot_id or existing_env.get("CLYNC_SLACK_BOT_ID", "")
    if bot_token and not bot_user_id:
        info = slack_bot._slack_api("auth.test", {}, token=bot_token)
        bot_user_id = info.get("user_id", "")
        bot_id = info.get("bot_id", "")

    if args.all_channels:
        channels: list[str] = []
    elif args.channel:
        channels = sorted({c.strip() for c in args.channel if c.strip()})
    else:
        channels = sorted(
            {c.strip() for c in existing_env.get("CLYNC_SLACK_ALLOWED_CHANNELS", "").split(",") if c.strip()}
        )
    allow_dm = not args.disable_dm

    _ensure_log_group(logs, f"/aws/lambda/{slack_fn}", extra_tags, owner, None)
    zip_bytes = _build_slack_bot_zip()

    env_vars = {
        "CLYNC_OWNER": owner,
        "CLYNC_SHARE_LAMBDA_ARN": state["lambda_arn"],
        "CLYNC_SLACK_SIGNING_SECRET": signing_secret,
        "CLYNC_SLACK_BOT_TOKEN": bot_token,
        "CLYNC_SLACK_BOT_USER_ID": bot_user_id,
        "CLYNC_SLACK_BOT_ID": bot_id,
        "CLYNC_SLACK_ALLOWED_CHANNELS": ",".join(channels),
        "CLYNC_SLACK_ALLOW_DM": "true" if allow_dm else "false",
    }
    if gh_app_id:
        env_vars["CLYNC_GITHUB_APP_ID"] = gh_app_id
    if gh_key_s3_uri:
        env_vars["CLYNC_GITHUB_PRIVATE_KEY_S3_URI"] = gh_key_s3_uri
    if gh_allowed:
        env_vars["CLYNC_GITHUB_ALLOWED_OWNERS"] = gh_allowed
    cfg = _ensure_lambda(
        lam,
        slack_fn,
        code={"ZipFile": zip_bytes},
        config={
            "Runtime": "python3.12",
            "Handler": "slack_bot.lambda_handler",
            "Role": role_arn,
            "Timeout": SLACK_BOT_TIMEOUT_SECS,
            "MemorySize": SLACK_BOT_MEMORY_MB,
            "Environment": {"Variables": env_vars},
        },
        tags=_tags_dict(extra_tags, owner),
    )
    fn_url = _ensure_function_url(lam, slack_fn)

    # Authorize this Slack bridge role for ask-only on the owner's share Lambda.
    share_cfg = lam.get_function_configuration(FunctionName=state["lambda_name"])
    share_env = dict(share_cfg.get("Environment", {}).get("Variables", {}))
    if share_env.get("CLYNC_SLACK_ROLE_PREFIX") != slack_role_prefix:
        share_env["CLYNC_SLACK_ROLE_PREFIX"] = slack_role_prefix
        lam.update_function_configuration(FunctionName=state["lambda_name"], Environment={"Variables": share_env})
        _wait_lambda_ready(lam, state["lambda_name"])

    state.update(
        {
            "slack_lambda_arn": cfg["FunctionArn"],
            "slack_function_url": fn_url,
            "slack_role_arn": role_arn,
            "slack_role_prefix": slack_role_prefix,
            "slack_allowed_channels": channels,
            "slack_allow_dm": allow_dm,
            "slack_bot_user_id": bot_user_id,
        }
    )
    _save_state(owner, state)
    print(
        json.dumps(
            {
                "slack_lambda_arn": cfg["FunctionArn"],
                "slack_function_url": fn_url,
                "slack_role_prefix": slack_role_prefix,
                "allowed_channels": channels,
                "allow_dm": allow_dm,
                "bot_user_id": bot_user_id,
            },
            indent=2,
        )
    )
    return 0


def _format_slack_bot_name(display_name: str, suffix: str) -> str:
    base = display_name.strip()
    suf = suffix.strip()
    return f"{base} {suf}" if suf else base


def cmd_slack_manifest(args: argparse.Namespace) -> int:
    """Print the Slack App Manifest JSON for an owner's bot."""
    import slack_bot

    display = _format_slack_bot_name(args.display_name, args.suffix)
    request_url = args.request_url
    if not request_url and args.owner:
        request_url = _load_state(args.owner).get("slack_function_url")
    manifest = slack_bot.build_slack_manifest(display, request_url=request_url)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _resolve_owner_state(owner: str | None) -> tuple[str, dict[str, Any]]:
    if owner:
        state = _load_state(owner)
        if not state:
            raise SystemExit(f"no cloud deployment state for owner {owner!r} at {_state_path(owner)}")
        return owner, state
    files = sorted(DATA_HOME.glob("cloud_*.json"))
    if len(files) == 1:
        found = files[0].stem[len("cloud_") :]
        return found, _load_state(found)
    if not files:
        raise SystemExit(f"no cloud deployment state under {DATA_HOME}; deploy first or pass --owner")
    owners = [f.stem[len("cloud_") :] for f in files]
    raise SystemExit(f"multiple owners found ({', '.join(owners)}); pass --owner")


def list_owner_asks(
    owner: str | None = None,
    *,
    profile: str | None = None,
    limit: int = 20,
    since: str | None = None,
    surface: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch persisted ask records from the owner's S3 bucket, newest first."""
    resolved_owner, state = _resolve_owner_state(owner)
    bucket = state.get("staging_bucket")
    region = state.get("region")
    account_id = state.get("account_id")
    if not bucket or not region or not account_id:
        raise SystemExit(f"owner {resolved_owner!r} state is incomplete; re-run deploy")
    use_profile = profile or share_client.resolve_profile_for_account(account_id)
    s3 = boto3.Session(profile_name=use_profile, region_name=region).client("s3")

    keys: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=f"{ASK_LOG_PREFIX}/"):
        for obj in page.get("Contents") or []:
            key = obj["Key"]
            if not key.endswith(".json") or key.startswith(f"{SLACK_INDEX_PREFIX}/"):
                continue
            if since:
                parts = key.split("/")
                if len(parts) >= 4 and f"{parts[1]}-{parts[2]}-{parts[3]}" < since:
                    continue
            keys.append(key)

    keys.sort(reverse=True)
    records: list[dict[str, Any]] = []
    for key in keys:
        if len(records) >= limit:
            break
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        rec = json.loads(body)
        if since and str(rec.get("asked_at", ""))[:10] < since:
            continue
        if surface and rec.get("surface") != surface:
            continue
        records.append(rec)
    return records


def format_asks(records: list[dict[str, Any]], *, full: bool = False) -> str:
    if not records:
        return "No recorded asks."
    lines: list[str] = []
    for rec in records:
        ts = str(rec.get("asked_at", ""))[:19].replace("T", " ")
        surface = rec.get("surface", "?")
        asker = rec.get("asker") or {}
        who = (
            asker.get("slack_user_name")
            or asker.get("slack_user_id")
            or str(asker.get("caller_arn", "")).rsplit("/", 1)[-1]
            or "unknown"
        )
        where = asker.get("channel_id") or ""
        loc = f" in {where}" if where else ""
        trig = f" ({asker['trigger']})" if asker.get("trigger") else ""
        lines.append(f"[{ts}Z] [{surface}{trig}] {who}{loc}")
        lines.append(f"  Q: {rec.get('question', '').strip()}")
        ans = (rec.get("answer") or "").strip()
        if full:
            for al in ans.splitlines():
                lines.append(f"  A: {al}")
            cits = [c.get("handle", "") for c in (rec.get("citations") or []) if c.get("handle")]
            if cits:
                lines.append(f"  Citations: {', '.join(cits)}")
        else:
            one_line = " ".join(ans.split())
            if len(one_line) > 160:
                one_line = one_line[:157] + "..."
            lines.append(f"  A: {one_line}")
        lines.append("")
    return "\n".join(lines).rstrip()


def cmd_asks(args: argparse.Namespace) -> int:
    records = list_owner_asks(
        args.owner,
        profile=args.profile,
        limit=max(1, int(args.limit)),
        since=args.since or None,
        surface=args.surface or None,
    )
    if args.json:
        print(json.dumps(records, indent=2, ensure_ascii=False))
    else:
        print(format_asks(records, full=bool(args.full)))
    return 0


def parse_slack_target(target: str) -> tuple[str, str, str]:
    """Parse a Slack permalink or `CHANNEL:TS` into `(channel_id, message_ts, thread_ts)`."""
    raw = target.strip()
    m = SLACK_PAIR_RE.match(raw)
    if m:
        return m.group(1), m.group(2), ""
    m = SLACK_LINK_RE.search(raw)
    if not m:
        raise ValueError(
            f"unrecognized Slack link or channel:ts {target!r} "
            "(expected https://<workspace>.slack.com/archives/<CHANNEL>/p<16digits> or <CHANNEL>:<TS>)"
        )
    channel_id = m.group(1)
    msg_ts = f"{m.group(2)}.{m.group(3)}"
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw).query)
    thread_ts = (qs.get("thread_ts") or [""])[0].strip()
    return channel_id, msg_ts, thread_ts


def _owner_s3_client(owner: str | None, profile: str | None) -> tuple[str, dict[str, Any], str, Any]:
    resolved_owner, state = _resolve_owner_state(owner)
    bucket = state.get("staging_bucket")
    region = state.get("region")
    account_id = state.get("account_id")
    if not bucket or not region or not account_id:
        raise SystemExit(f"owner {resolved_owner!r} state is incomplete; re-run deploy")
    use_profile = profile or share_client.resolve_profile_for_account(account_id)
    s3 = boto3.Session(profile_name=use_profile, region_name=region).client("s3")
    return resolved_owner, state, use_profile, s3


def trace_slack_link(
    target: str,
    *,
    owner: str | None = None,
    profile: str | None = None,
    resolve_citations: bool = True,
) -> dict[str, Any]:
    """Reverse-trace a Slack permalink (or `CHANNEL:TS`) to its persisted S3 ask log and resolved citations."""
    channel_id, msg_ts, thread_ts = parse_slack_target(target)
    resolved_owner, state, use_profile, s3 = _owner_s3_client(owner, profile)
    bucket = state["staging_bucket"]

    ask_key = ""
    match_via = ""
    record: dict[str, Any] | None = None

    # 1. O(1) lookup via asks/by-slack/<channel>/<ts>.json (msg_ts first, then thread_ts if present).
    for label, candidate_ts in (("direct_index", msg_ts), ("thread_index", thread_ts)):
        if not candidate_ts:
            continue
        idx_key = f"{SLACK_INDEX_PREFIX}/{channel_id}/{candidate_ts}.json"
        try:
            idx = json.loads(s3.get_object(Bucket=bucket, Key=idx_key)["Body"].read().decode("utf-8"))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                continue
            raise
        pointed = str(idx.get("ask_key") or "")
        if pointed:
            record = json.loads(s3.get_object(Bucket=bucket, Key=pointed)["Body"].read().decode("utf-8"))
            ask_key = pointed
            match_via = f"{label}:{idx.get('role', 'reply')}"
            break

    # 2. Fallback for asks logged before by-slack indexing: scan that UTC date (+ next day for midnight rollover).
    if record is None:
        target_epoch = float(msg_ts)
        base_dt = datetime.fromtimestamp(target_epoch, tz=timezone.utc)
        date_prefixes = sorted(
            {
                f"{ASK_LOG_PREFIX}/{dt:%Y/%m/%d}/"
                for dt in (base_dt - timedelta(days=1), base_dt, base_dt + timedelta(days=1))
            }
        )
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        paginator = s3.get_paginator("list_objects_v2")
        for pref in date_prefixes:
            for page in paginator.paginate(Bucket=bucket, Prefix=pref):
                for obj in page.get("Contents") or []:
                    key = obj["Key"]
                    if not key.endswith(".json"):
                        continue
                    rec = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8"))
                    asker = rec.get("asker") or {}
                    if asker.get("channel_id") != channel_id:
                        continue
                    if msg_ts in (asker.get("reply_ts"), asker.get("question_ts")):
                        record, ask_key, match_via = rec, key, "date_scan_exact_ts"
                        break
                    if thread_ts:
                        if asker.get("thread_ts") == thread_ts:
                            asked_at = rec.get("asked_at", "")
                            delta = abs(datetime.fromisoformat(asked_at).timestamp() - target_epoch) if asked_at else 9999.0
                            candidates.append((delta, key, rec))
                    else:
                        asked_at = rec.get("asked_at", "")
                        if asked_at:
                            delta = datetime.fromisoformat(asked_at).timestamp() - target_epoch
                            if -5.0 <= delta <= 180.0:
                                candidates.append((abs(delta), key, rec))
                if record is not None:
                    break
            if record is not None:
                break
        if record is None and candidates:
            candidates.sort(key=lambda item: item[0])
            _, ask_key, record = candidates[0]
            match_via = "date_scan_timestamp_window"

    if record is None:
        raise SystemExit(f"no clync-share ask record found for {channel_id}:{msg_ts} in s3://{bucket}/{ASK_LOG_PREFIX}/")

    resolved_citations: list[dict[str, Any]] = []
    if resolve_citations and record.get("citations") and state.get("lambda_arn"):
        for cit in record["citations"]:
            handle = cit.get("handle")
            if not handle:
                continue
            res = share_client.invoke_share_lambda(
                state["lambda_arn"],
                "resolve_citation",
                {"handle": handle},
                profile=use_profile,
                region=state["region"],
            )
            resolved_citations.append(res)

    return {
        "owner": resolved_owner,
        "target": {"channel_id": channel_id, "ts": msg_ts, "thread_ts": thread_ts},
        "s3_uri": f"s3://{bucket}/{ask_key}",
        "match_via": match_via,
        "record": record,
        "resolved_citations": resolved_citations,
    }


def format_trace(result: dict[str, Any]) -> str:
    rec = result["record"]
    asker = rec.get("asker") or {}
    who = asker.get("slack_user_name") or asker.get("slack_user_id") or asker.get("caller_arn", "unknown")
    lines = [
        f"Trace      : {result['s3_uri']} ({result['match_via']})",
        f"Ask ID     : {rec.get('id', '?')}  at {rec.get('asked_at', '?')}",
        f"Surface    : {rec.get('surface', '?')} ({asker.get('trigger', '-')})  channel={asker.get('channel_id', '-')}  asker={who}",
        f"Slack TS   : question={asker.get('question_ts', '-')}  reply={asker.get('reply_ts', '-')}  thread={asker.get('thread_ts', '-')}",
        f"Model      : {rec.get('model_id', '(unrecorded)')}  region={rec.get('bedrock_region', '-')}  persona_used={rec.get('persona_used', '(unrecorded)')}",
        "",
        f"Question   : {rec.get('question', '').strip()}",
    ]
    ctx = rec.get("thread_context") or []
    if ctx:
        lines.append(f"Context    : {len(ctx)} prior turn(s)")
    lines.append("")
    lines.append("Answer:")
    for al in (rec.get("answer") or "").strip().splitlines():
        lines.append(f"  {al}")

    tool_calls = rec.get("tool_calls") or []
    if tool_calls:
        lines.extend(["", f"Tool calls ({len(tool_calls)}):"])
        for tc in tool_calls:
            lines.append(
                f"  r{tc.get('round', '?')} {tc.get('tool', '?')}({json.dumps(tc.get('input') or {}, ensure_ascii=False)}) -> {tc.get('returned', 0)} item(s)"
            )

    slots = rec.get("retrieved_slots") or []
    if slots:
        lines.extend(["", f"Retrieved snippets ({len(slots)}):"])
        for s in slots:
            mark = f"CITED {s['handle']}" if s.get("cited") else "uncited"
            lines.append(
                f"  [{s['slot']}] ({mark}) sim={s.get('dense_sim', 0):.3f} "
                f"[{s.get('source')}/{s.get('sender')}] {s.get('date')} {s.get('unit_name') or s.get('unit_id')} "
                f"(uuid={s.get('unit_id')}, msg_idx={s.get('msg_idx')})"
            )

    cits = rec.get("citations") or []
    if not cits:
        lines.extend(["", "Citations  : none (ungrounded / extrapolated from general principles)"])
    elif result.get("resolved_citations"):
        lines.extend(["", f"Resolved citations ({len(result['resolved_citations'])}):"])
        for rc in result["resolved_citations"]:
            lines.append("-" * 60)
            lines.append(rc.get("text") or json.dumps(rc, ensure_ascii=False, indent=2))
    else:
        lines.extend(["", f"Citations ({len(cits)}): " + ", ".join(c.get("handle", "") for c in cits)])
    return "\n".join(lines)


def cmd_trace(args: argparse.Namespace) -> int:
    res = trace_slack_link(
        args.target,
        owner=args.owner or None,
        profile=args.profile or None,
        resolve_citations=not args.no_resolve,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(format_trace(res))
    return 0


def _local_persona_path(owner: str) -> Path:
    return DATA_HOME / f"persona_{owner}.json"


def _load_persona_s3(s3: Any, bucket: str) -> dict[str, Any]:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=PERSONA_KEY)["Body"].read().decode("utf-8"))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return {}
        raise


def _save_persona_s3(s3: Any, bucket: str, persona: dict[str, Any]) -> None:
    payload = {
        "stance_principles": str(persona.get("stance_principles") or "").strip(),
        "voice_guide": str(persona.get("voice_guide") or "").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    s3.put_object(
        Bucket=bucket,
        Key=PERSONA_KEY,
        Body=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
        ContentType="application/json; charset=utf-8",
        ServerSideEncryption="AES256",
    )


def render_persona_markdown(persona: dict[str, Any]) -> str:
    stance = str(persona.get("stance_principles") or "").strip()
    voice = str(persona.get("voice_guide") or "").strip()
    return f"{VOICE_STANCE_HEADING}\n\n{stance}\n\n{VOICE_GUIDE_HEADING}\n\n{voice}\n"


def parse_persona_markdown(text: str) -> dict[str, str]:
    stance_lines: list[str] = []
    voice_lines: list[str] = []
    section: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower() == VOICE_STANCE_HEADING.lower():
            section = "stance"
            continue
        if stripped.lower() == VOICE_GUIDE_HEADING.lower():
            section = "voice"
            continue
        if section == "stance":
            stance_lines.append(line)
        elif section == "voice":
            voice_lines.append(line)
    if section is None:
        raise ValueError(f"missing {VOICE_STANCE_HEADING!r} / {VOICE_GUIDE_HEADING!r} sections")
    return {
        "stance_principles": "\n".join(stance_lines).strip(),
        "voice_guide": "\n".join(voice_lines).strip(),
    }


def _collect_in_scope_voice_corpus(con: Any, scope: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Sample only in-scope dream insights and owner turns for persona distillation."""
    import dream

    resolved = _resolve_scope(con, scope)
    in_scope = resolved.in_scope
    kept_ranges = resolved.kept_ranges

    insights: list[str] = []
    insight_rows = con.execute(
        "SELECT u.unit_id, m.text FROM units u JOIN messages m ON m.unit_id = u.unit_id "
        "WHERE u.source = %s AND m.text IS NOT NULL ORDER BY u.updated_at DESC NULLS LAST",
        (dream.DREAM_SOURCE,),
    ).fetchall()
    for r in insight_rows:
        if r["unit_id"] in in_scope:
            txt = (r["text"] or "").strip()
            if txt:
                insights.append(txt[:500])
                if len(insights) >= VOICE_MAX_INSIGHTS:
                    break

    raw_uids = [uid for uid, ranges in kept_ranges.items() if ranges and uid in in_scope]
    turns: list[str] = []
    if raw_uids:
        rows = con.execute(
            "WITH ranked AS ("
            "  SELECT m.unit_id, m.idx, m.text, u.source, u.updated_at, "
            "         row_number() OVER (PARTITION BY m.unit_id ORDER BY m.idx DESC) AS rn "
            "  FROM messages m JOIN units u ON u.unit_id = m.unit_id "
            "  WHERE m.unit_id = ANY(%s) AND u.source <> %s AND m.sender IN ('user', 'human', 'user_answer') "
            "    AND length(coalesce(m.text, '')) BETWEEN 60 AND 1200"
            ") "
            "SELECT unit_id, idx, text, source FROM ranked WHERE rn <= 3 "
            "ORDER BY updated_at DESC NULLS LAST, idx DESC LIMIT %s",
            (raw_uids, dream.DREAM_SOURCE, VOICE_MAX_TURNS * 3),
        ).fetchall()
        for r in rows:
            uid = r["unit_id"]
            idx = r["idx"]
            if idx is None or not any(lo <= idx <= hi for lo, hi in kept_ranges.get(uid, [])):
                continue
            turns.append(f"[{r['source']}] {r['text'].strip()[:600]}")
            if len(turns) >= VOICE_MAX_TURNS:
                break
    return insights, turns


def _fetch_gh_voice_samples(limit: int = 30) -> str:
    """Pull the logged-in user's own recent GitHub issue/PR review comments locally as human-facing voice samples."""
    login = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True, check=True).stdout.strip()
    if not login:
        return ""
    res = subprocess.run(
        ["gh", "api", f"users/{login}/events?per_page=100"],
        capture_output=True,
        text=True,
        check=True,
    )
    events = json.loads(res.stdout or "[]")
    snippets: list[str] = []
    for ev in events:
        etype = ev.get("type")
        if etype in ("IssueCommentEvent", "PullRequestReviewCommentEvent"):
            body = ((ev.get("payload") or {}).get("comment") or {}).get("body") or ""
        elif etype == "PullRequestReviewEvent":
            body = ((ev.get("payload") or {}).get("review") or {}).get("body") or ""
        else:
            continue
        cleaned = body.strip()
        if len(cleaned) >= 40:
            snippets.append(cleaned[:500])
            if len(snippets) >= limit:
                break
    return "\n---\n".join(snippets)


def build_persona(
    owner: str,
    *,
    samples_file: str | None = None,
    from_gh: bool = False,
    model: str = VOICE_DEFAULT_MODEL,
) -> dict[str, Any]:
    """Distill a per-owner persona (`stance_principles` + `voice_guide`) from in-scope clync history."""
    import dream

    scope = _load_scope(owner)
    with clync.connect_pg() as con:
        insights, turns = _collect_in_scope_voice_corpus(con, scope)
    if not insights and not turns and not samples_file and not from_gh:
        raise SystemExit(f"no in-scope insights or owner turns found for {owner!r}; configure scope first")

    human_parts: list[str] = []
    if samples_file:
        human_parts.append(Path(samples_file).expanduser().read_text(encoding="utf-8").strip())
    if from_gh:
        gh_text = _fetch_gh_voice_samples()
        if gh_text:
            human_parts.append(gh_text)

    sections: list[str] = [f"Owner slug: {owner}"]
    if insights:
        sections.append("## In-scope distilled insights (for stance_principles)\n" + "\n".join(f"- {x}" for x in insights))
    if turns:
        sections.append("## In-scope owner turns (agent/chat history — for stance_principles ONLY, NOT agent-command tone)\n" + "\n\n".join(turns))
    if human_parts:
        sections.append("## Human-facing writing samples (for voice_guide)\n" + "\n\n".join(human_parts))
    else:
        sections.append("## Human-facing writing samples\n(None provided — derive a natural, conversational colleague-to-colleague voice_guide without copying coding-agent prompt register.)")

    prompt = "\n\n".join(sections)[:VOICE_MAX_PROMPT_CHARS]
    out, usage = dream._run_worker(prompt, VOICE_BUILD_SCHEMA, system=VOICE_BUILD_SYSTEM, model=model)
    persona = {
        "stance_principles": str(out["stance_principles"]).strip(),
        "voice_guide": str(out["voice_guide"]).strip(),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "in_scope_insights": len(insights),
            "in_scope_turns": len(turns),
            "samples_file": bool(samples_file),
            "from_gh": bool(from_gh),
            "model": model,
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        },
    }
    _write_private_json(_local_persona_path(owner), persona)
    return persona


def cmd_voice(args: argparse.Namespace) -> int:
    """Owner CLI (`clync voice show|build|edit|set|clear`) for customizing stance principles and voice guide."""
    action = getattr(args, "voice_action", None) or "show"
    owner, state, _, s3 = _owner_s3_client(getattr(args, "owner", "") or None, getattr(args, "profile", "") or None)
    bucket = state["staging_bucket"]

    if action == "show":
        persona = _load_persona_s3(s3, bucket)
        if getattr(args, "json", False):
            print(json.dumps(persona, indent=2, ensure_ascii=False))
        elif not persona:
            print(f"No voice/stance profile uploaded for {owner!r}. Run `clync voice build` or `clync voice edit`.")
        else:
            print(render_persona_markdown(persona).rstrip())
        return 0

    if action == "clear":
        s3.delete_object(Bucket=bucket, Key=PERSONA_KEY)
        print(json.dumps({"cleared": f"s3://{bucket}/{PERSONA_KEY}"}))
        return 0

    if action == "set":
        if not args.stance_file and not args.voice_file:
            raise SystemExit("pass --stance-file and/or --voice-file")
        existing = _load_persona_s3(s3, bucket)
        if args.stance_file:
            existing["stance_principles"] = Path(args.stance_file).expanduser().read_text(encoding="utf-8").strip()
        if args.voice_file:
            existing["voice_guide"] = Path(args.voice_file).expanduser().read_text(encoding="utf-8").strip()
        _save_persona_s3(s3, bucket, existing)
        _write_private_json(_local_persona_path(owner), existing)
        print(
            json.dumps(
                {
                    "s3_uri": f"s3://{bucket}/{PERSONA_KEY}",
                    "stance_chars": len(existing.get("stance_principles", "")),
                    "voice_chars": len(existing.get("voice_guide", "")),
                },
                indent=2,
            )
        )
        return 0

    if action == "build":
        persona = build_persona(
            owner,
            samples_file=getattr(args, "samples", None) or None,
            from_gh=bool(getattr(args, "from_gh", False)),
            model=getattr(args, "model", VOICE_DEFAULT_MODEL) or VOICE_DEFAULT_MODEL,
        )
        local_path = _local_persona_path(owner)
        if getattr(args, "upload", False):
            _save_persona_s3(s3, bucket, persona)
            dest = f"uploaded to s3://{bucket}/{PERSONA_KEY}"
        else:
            dest = f"saved locally to {local_path} (review, then run `clync voice edit --draft` or re-run with `--upload`)"
        print(render_persona_markdown(persona).rstrip())
        print(f"\n[{dest}; sources={json.dumps(persona['sources'])}]")
        return 0

    if action == "edit":
        local_path = _local_persona_path(owner)
        use_draft = bool(getattr(args, "draft", False))
        if use_draft:
            if not local_path.exists():
                raise SystemExit(f"no local draft at {local_path}; run `clync voice build` first")
            current = json.loads(local_path.read_text(encoding="utf-8"))
        else:
            current = _load_persona_s3(s3, bucket)
        initial = render_persona_markdown(current)
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
        with tempfile.NamedTemporaryFile("w+", suffix=".md", prefix=f"clync-voice-{owner}-", delete=False, encoding="utf-8") as tf:
            tf.write(initial)
            tmp_path = Path(tf.name)
        os.chmod(tmp_path, 0o600)
        try:
            subprocess.run([*shlex.split(editor), str(tmp_path)], check=True)
            edited = tmp_path.read_text(encoding="utf-8")
        finally:
            tmp_path.unlink(missing_ok=True)
        if edited == initial and not use_draft:
            print("No changes; nothing uploaded.")
            return 0
        parsed = parse_persona_markdown(edited)
        _save_persona_s3(s3, bucket, parsed)
        _write_private_json(local_path, {**parsed, "updated_at": datetime.now(timezone.utc).isoformat()})
        print(
            json.dumps(
                {
                    "s3_uri": f"s3://{bucket}/{PERSONA_KEY}",
                    "stance_chars": len(parsed["stance_principles"]),
                    "voice_chars": len(parsed["voice_guide"]),
                },
                indent=2,
            )
        )
        return 0

    raise SystemExit(f"unknown voice action: {action!r}")


def cmd_persona_set(args: argparse.Namespace) -> int:
    """Upload or clear the owner's private stance principles and voice guide in their S3 bucket."""
    if args.clear:
        args.voice_action = "clear"
    else:
        args.voice_action = "set"
    return cmd_voice(args)


def cmd_persona_show(args: argparse.Namespace) -> int:
    args.voice_action = "show"
    args.json = True
    return cmd_voice(args)


def _build_dbproxy_zip() -> bytes:
    """Proxy Lambda package: its two modules plus psycopg built for Lambda's Linux arm64 runtime."""
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp)
        subprocess.run(
            [
                "uv", "pip", "install", "--target", str(pkg),
                "--python-platform", "aarch64-manylinux2014", "--python-version", "3.12",
                DBPROXY_REQUIREMENT,
            ],
            check=True,
        )
        for module in ("store.py", "dbproxy.py"):
            shutil.copy2(HERE / module, pkg / module)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(pkg.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.name != ".lock":
                    zf.write(path, arcname=path.relative_to(pkg).as_posix())
        return buf.getvalue()


def _allow_only_share_role_to_invoke(lam, fn_name: str, share_role_arn: str) -> None:
    try:
        existing = json.loads(lam.get_policy(FunctionName=fn_name)["Policy"])["Statement"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise
        existing = []
    for statement in existing:
        lam.remove_permission(FunctionName=fn_name, StatementId=statement["Sid"])
    lam.add_permission(
        FunctionName=fn_name,
        StatementId="AllowOwnerShareRole",
        Action="lambda:InvokeFunction",
        Principal=share_role_arn,
    )


def cmd_deploy_data(args: argparse.Namespace) -> int:
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    account_id = session.client("sts").get_caller_identity()["Account"]
    iam = session.client("iam")
    ec2 = session.client("ec2")
    lam = session.client("lambda")
    logs = session.client("logs")

    owner = args.owner
    extra_tags = _parse_tags(args.tags)
    fn_name = _dbproxy_name(owner)
    role_name = f"{fn_name}-role"
    sg_name = f"{fn_name}-sg"
    db_schema = f"clync_{owner}"
    db_user = args.db_user or f"clync_{owner}"
    subnets = [s.strip() for s in args.subnets.split(",") if s.strip()]
    tags = _dbproxy_tags(extra_tags, owner, args.region, args.share_role_arn)

    print(f"[1/4] IAM role {role_name} & SG {sg_name}...")
    role_arn, _ = _ensure_iam_role(
        iam,
        role_name,
        LAMBDA_ASSUME_POLICY,
        {"clync-share-dbproxy": _dbproxy_role_policy(args.region, account_id, args.db_resource_id, db_user)},
        ["arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole"],
        _tags_kv(extra_tags, owner),
    )
    sg_id = _ensure_security_group(ec2, args.vpc_id, sg_name, args.rds_sg_id, extra_tags, owner)

    print("[2/4] Proxy package (psycopg for Linux arm64, Python 3.12)...")
    zip_bytes = _build_dbproxy_zip()

    print(f"[3/4] Lambda {fn_name} ({DBPROXY_MEMORY_MB} MB, arm64, in VPC)...")
    _ensure_log_group(logs, f"/aws/lambda/{fn_name}", extra_tags, owner, None)
    cfg = _ensure_lambda(
        lam,
        fn_name,
        code={"ZipFile": zip_bytes},
        config={
            "Runtime": "python3.12",
            "Handler": "dbproxy.lambda_handler",
            "Role": role_arn,
            "Timeout": LAMBDA_TIMEOUT_SECS,
            "MemorySize": DBPROXY_MEMORY_MB,
            "VpcConfig": {"SubnetIds": subnets, "SecurityGroupIds": [sg_id]},
            "Environment": {
                "Variables": {
                    "CLYNC_OWNER": owner,
                    "CLYNC_DB_SCHEMA": db_schema,
                    "CLYNC_DB_HOST": args.db_host,
                    "CLYNC_DB_PORT": str(args.db_port),
                    "CLYNC_DB_NAME": args.db_name,
                    "CLYNC_DB_USER": db_user,
                    "CLYNC_DB_CLUSTER_RESOURCE_ID": args.db_resource_id,
                }
            },
        },
        tags=tags,
    )

    print(f"[4/4] Invoke permission: only {args.share_role_arn}...")
    _allow_only_share_role_to_invoke(lam, fn_name, args.share_role_arn)
    print(json.dumps({"dbproxy_arn": cfg["FunctionArn"], "dbproxy_role_arn": role_arn}, indent=2))
    return 0


def _filter_changed_units(
    units: list[dict[str, Any]], pushed_units: dict[str, str], *, full: bool
) -> list[dict[str, Any]]:
    if full:
        return list(units)
    changed = []
    for u in units:
        stamp = u["updated_at"].isoformat() if u.get("updated_at") else ""
        if pushed_units.get(u["unit_id"]) != stamp:
            changed.append(u)
    return changed


def _encrypt_unit_group(
    cipher: ClyncCipher,
    units: list[dict[str, Any]],
    msgs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[str]]:
    """Return (unit_records, msg_records, chunk_records) for FK-safe, HNSW-safe batching."""
    unit_records: list[str] = []
    msg_records: list[str] = []
    chunk_records: list[str] = []
    for u in units:
        meta_json = json.dumps(
            {
                "kind": u["kind"],
                "source": u["source"],
                "title": u["title"],
                "summary": u["summary"],
                "model": u["model"],
                "project_name": u["project_name"],
                "repo": u["repo"],
                "worktree": u["worktree"],
                "git_branch": u["git_branch"],
            }
        )
        unit_records.append(
            json.dumps(
                {
                    "t": "unit",
                    "unit_id": u["unit_id"],
                    "source_hmac": cipher.hmac_facet("source", u["source"]),
                    "kind_hmac": cipher.hmac_facet("kind", u["kind"]),
                    "repo_hmac": cipher.hmac_facet("repo", u["repo"]),
                    "project_hmac": cipher.hmac_facet("project", u["project_name"]),
                    "updated_at": u["updated_at"].isoformat() if u["updated_at"] else None,
                    "meta_ct": cipher.encrypt_text(meta_json, aad=f"units:{u['unit_id']}"),
                }
            )
        )
    for m in msgs:
        if m["idx"] is None:
            continue
        payload = json.dumps({"sender": m["sender"], "text": m["text"] or ""})
        msg_records.append(
            json.dumps(
                {
                    "t": "msg",
                    "unit_id": m["unit_id"],
                    "msg_idx": int(m["idx"]),
                    "sender_hmac": cipher.hmac_facet("sender", m["sender"]),
                    "created_at": m["created_at"].isoformat() if m["created_at"] else None,
                    "payload_ct": cipher.encrypt_text(payload, aad=f"messages:{m['unit_id']}:{m['idx']}"),
                }
            )
        )
    if chunks:
        dense_mat = np.asarray([parse_dense_literal(c["dense"]) for c in chunks], dtype=np.float32)
        rot_mat = cipher.rotate_dense_batch(dense_mat)
        for c, rot_row in zip(chunks, rot_mat):
            payload = json.dumps(
                {
                    "source": c["source"],
                    "unit_name": c["unit_name"],
                    "sender": c["sender"],
                    "lang": c["lang"],
                    "text": c["text"],
                }
            )
            perm_sparse = cipher.permute_sparse_literal(c["sparse"])
            chunk_records.append(
                json.dumps(
                    {
                        "t": "chunk",
                        "chunk_id": c["chunk_id"],
                        "unit_id": c["unit_id"],
                        "source_hmac": cipher.hmac_facet("source", c["source"]),
                        "repo_hmac": cipher.hmac_facet("repo", c["repo"]),
                        "project_hmac": cipher.hmac_facet("project", c["project_name"]),
                        "sender_hmac": cipher.hmac_facet("sender", c["sender"]),
                        "lang_hmac": cipher.hmac_facet("lang", c["lang"]),
                        "msg_idx": c["msg_idx"],
                        "chunk_idx": c["chunk_idx"],
                        "updated_at": c["updated_at"].isoformat() if c["updated_at"] else None,
                        "payload_ct": cipher.encrypt_text(payload, aad=f"chunks:{c['chunk_id']}"),
                        "dense": dense_literal(rot_row),
                        "sparse": perm_sparse,
                    }
                )
            )
    return unit_records, msg_records, chunk_records


def _upload_and_ingest_batch(
    *,
    owner: str,
    profile: str | None,
    region: str,
    bucket: str,
    lambda_arn: str,
    tag: str,
    batch: list[str],
) -> dict[str, int]:
    raw_gz = gzip.compress(("\n".join(batch) + "\n").encode("utf-8"), compresslevel=1)
    digest = hashlib.sha256(raw_gz).hexdigest()[:12]
    key = f"{owner}/push/{int(time.time())}-{tag}-{digest}.ndjson.gz"
    s3 = boto3.Session(profile_name=profile, region_name=region).client("s3")
    s3.put_object(Bucket=bucket, Key=key, Body=raw_gz)
    res = share_client.invoke_share_lambda(
        lambda_arn,
        "ingest",
        {"s3_key": key, "ensure_hnsw": False},
        profile=profile,
        region=region,
        read_timeout=LAMBDA_TIMEOUT_SECS + 30,
    )
    return {k: int(v) for k, v in (res.get("ingested") or {}).items()}


def _web_chat_counts(con) -> dict[str, dict[str | None, dict[str | None, int]]]:
    """Per origin, unit counts by account (None = not recorded) then project name (None = in no project),
    over units with no working directory."""
    import dream

    rows = con.execute(
        "SELECT source, org_uuid, project_name, count(*) AS n FROM units WHERE cwd IS NULL AND source <> %s "
        "GROUP BY source, org_uuid, project_name",
        (dream.DREAM_SOURCE,),
    ).fetchall()
    counts: dict[str, dict[str | None, dict[str | None, int]]] = {}
    for r in rows:
        counts.setdefault(r["source"], {}).setdefault(r["org_uuid"], {})[r["project_name"]] = r["n"]
    return counts


def _survey_projects(by_project: dict[str | None, int]) -> dict[str, Any]:
    """Units per project name, and units in none."""
    return {
        "units": sum(by_project.values()),
        "by_project": dict(sorted(((k, n) for k, n in by_project.items() if k is not None), key=lambda kv: -kv[1])),
        "no_project": by_project.get(None, 0),
    }


def _survey_web_chats(counts: dict[str, dict[str | None, dict[str | None, int]]]) -> dict[str, Any]:
    """Per origin without working directories: its project breakdown, then the same per account.

    `accounts` is ACCOUNT_NOT_RECORDED for an origin whose units carry no account identifier.
    """
    survey: dict[str, Any] = {}
    for origin, by_account in sorted(counts.items()):
        merged: dict[str | None, int] = {}
        for by_project in by_account.values():
            for project, n in by_project.items():
                merged[project] = merged.get(project, 0) + n
        entry = _survey_projects(merged)
        recorded = {a: by for a, by in by_account.items() if a is not None}
        if recorded:
            entry["accounts"] = {a: _survey_projects(by) for a, by in sorted(recorded.items())}
            if None in by_account:
                entry["no_account"] = _survey_projects(by_account[None])
        else:
            entry["accounts"] = ACCOUNT_NOT_RECORDED
        survey[origin] = entry
    return survey


def cmd_scope_survey(args: argparse.Namespace) -> int:
    import dream

    with clync.connect_pg() as con:
        web_chat_counts = _web_chat_counts(con)
        origin_rows = con.execute(
            "SELECT source, count(*) AS units, count(cwd) AS with_directory FROM units GROUP BY source ORDER BY units DESC"
        ).fetchall()
        cwd_rows = con.execute(
            "SELECT cwd, source, count(*) AS n FROM units WHERE cwd IS NOT NULL GROUP BY cwd, source"
        ).fetchall()

    print(
        json.dumps(
            {
                "origins": {
                    r["source"]: {"units": r["units"], "with_directory": r["with_directory"]}
                    for r in origin_rows
                    if r["source"] != dream.DREAM_SOURCE
                },
                "insights": sum(r["units"] for r in origin_rows if r["source"] == dream.DREAM_SOURCE),
                "web_chats": _survey_web_chats(web_chat_counts),
                "under": args.under,
                "directories": _aggregate_directories(
                    {(r["cwd"], r["source"]): r["n"] for r in cwd_rows}, under=args.under
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _embed_meaning(text: str) -> np.ndarray:
    import search  # loads the embedding model, so only when a meaning is given

    (dense,), _ = search._embed([text], max_length=search.QUERY_MAX_LENGTH)
    return scope_topics.unit_vector(np.asarray(dense, dtype=np.float64))


def _meaning_rules(pairs: list[list[str]]) -> list[dict[str, Any]]:
    """(text, cut-off) pairs as saved rules; each keeps its text's vector so push never loads the model."""
    parsed = []
    for text, cutoff in pairs:
        if not text.strip():
            raise SystemExit("a --deny-meaning text cannot be empty")
        try:
            value = float(cutoff)
        except ValueError:
            raise SystemExit(f"--deny-meaning cut-off {cutoff!r} is not a number") from None
        if not 0 < value <= 1:
            raise SystemExit(f"--deny-meaning cut-off {cutoff!r} must be above 0 and at most 1 (a cosine similarity)")
        parsed.append((text, value))
    return [
        {"text": text, "cutoff": value, "vector": _embed_meaning(text).tolist()} for text, value in sorted(set(parsed))
    ]


def _scope_view(scope: dict[str, Any]) -> dict[str, Any]:
    """The scope as shown to people: the vectors stay in the file."""
    view = {**scope, "meaning_deny": [{"text": r["text"], "cutoff": r["cutoff"]} for r in scope["meaning_deny"]]}
    if scope["topics"] is not None:
        view["topics"] = [
            {k: t[k] for k in ("id", "segments", "conversations", "text_share", "approved", "sample_titles") if k in t}
            for t in scope["topics"]
        ]
    return view


def cmd_scope_set(args: argparse.Namespace) -> int:
    with clync.connect_pg() as con:
        dir_origins = {r["source"] for r in con.execute("SELECT DISTINCT source FROM units WHERE cwd IS NOT NULL")}
        web_chat_counts = _web_chat_counts(con)
    store_projects = {
        o: {p for by in by_acct.values() for p in by if p is not None} for o, by_acct in web_chat_counts.items()
    }
    store_accounts = {o: {a for a in by_acct if a is not None} for o, by_acct in web_chat_counts.items()}
    scope = _build_scope(
        args.origins,
        args.path_prefixes,
        args.projects,
        args.accounts,
        args.deny,
        dir_origins=dir_origins,
        store_projects=store_projects,
        store_accounts=store_accounts,
    )
    scope["meaning_deny"] = _meaning_rules(args.deny_meaning)
    # the topic decision and the per-conversation and per-segment decisions are review work: replacing the allow-lists keeps them
    path = _scope_path(args.owner)
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    scope["topics"] = earlier.get("topics")
    scope["conversation_decisions"] = earlier.get("conversation_decisions", {})
    scope["segment_decisions"] = earlier.get("segment_decisions", {})
    _write_private_json(path, scope)
    print(json.dumps(_scope_view(scope), indent=2, ensure_ascii=False))
    print("Saved. The next push applies it and removes pushed units that fall outside it from the cloud copy.")
    return 0


def cmd_scope_show(args: argparse.Namespace) -> int:
    print(json.dumps(_scope_view(_load_scope(args.owner)), indent=2, ensure_ascii=False))
    return 0


def _unit_group(u: dict[str, Any]) -> str:
    """The top-level directory of a unit with a working directory, else its project (web chat) or insight."""
    import dream

    if u["source"] == dream.DREAM_SOURCE:
        return "(insight)"
    if u["cwd"] is not None:
        return next(iter(_aggregate_directories({(u["cwd"], u["source"]): 1}, under=None)))
    return u["project_name"] or "(no project)"


def _where(u: dict[str, Any]) -> str:
    """A conversation's working directory, or its project (web chat)."""
    return u["cwd"] or _unit_group(u)


def _spread(items: list[Any], n: int) -> list[Any]:
    """`n` items evenly spaced through `items` (all of them when there are no more than `n`)."""
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def _text_size(chars: int, total: int) -> dict[str, Any]:
    """A size in characters, with the approximate tokens and the share of `total` characters."""
    return {"chars": chars, "approx_tokens": chars // CHARS_PER_TOKEN, "share": round(chars / total, 3) if total else 0.0}


def _excerpts(con, segments: list[_Segment]) -> dict[str, str]:
    """Segment id -> the start of the message holding the segment's chunk nearest its vector (its first message when it has no vector)."""
    out: dict[str, str] = {}
    for s in segments:
        if s.vector is None:
            row = con.execute(
                "SELECT left(coalesce(embed_text, text), %s) AS text FROM messages "
                "WHERE unit_id = %s AND idx BETWEEN %s AND %s AND coalesce(embed_text, text) <> '' "
                "ORDER BY idx LIMIT 1",
                (EXCERPT_CHARS * 4, s.unit_id, s.first, s.last),
            ).fetchone()
        else:
            row = con.execute(
                "SELECT left(coalesce(m.embed_text, m.text), %s) AS text FROM chunks c "
                "JOIN messages m ON m.unit_id = c.unit_id AND m.idx = c.msg_idx "
                "WHERE c.unit_id = %s AND c.msg_idx BETWEEN %s AND %s ORDER BY c.dense <=> %s::vector LIMIT 1",
                (EXCERPT_CHARS * 4, s.unit_id, s.first, s.last, dense_literal(s.vector)),
            ).fetchone()
        out[s.id] = " ".join(row["text"].split())[:EXCERPT_CHARS] if row else ""
    return out


def _position(s: _Segment) -> str:
    end = "end" if s.last == scope_topics.UNBOUNDED else s.last
    return f"segment {s.position} of {s.of}, messages {s.first}-{end}"


def _segment_row(s: _Segment, u: dict[str, Any], excerpt: str, **extra: Any) -> dict[str, Any]:
    return {
        "segment": s.id,
        "title": u["title"],
        "origin": u["source"],
        "where": _where(u),
        "position": _position(s),
        "chars": s.chars,
        "excerpt": excerpt,
        **extra,
    }


def _titles(segments: list[_Segment], by_id: dict[str, dict[str, Any]]) -> list[str]:
    """Each segment's conversation title, or its conversation id when it has none, for telling samples apart."""
    return [by_id[s.unit_id]["title"] or s.unit_id for s in segments]


def _deny_report(
    keyword: str,
    hits: _KeywordHits,
    candidates: _Candidates,
    scope: dict[str, Any],
    segments: list[_Segment],
    by_id: dict[str, dict[str, Any]],
    sample: int,
) -> dict[str, Any]:
    """What denying `keyword` would drop: the segments with a message hit, the conversations hit in their
    title or summary, and the insights that follow them."""
    import dream

    insight_ids = {u["unit_id"] for u in candidates.units if u["source"] == dream.DREAM_SOURCE}
    whole = set(hits.whole) | (hits.unit_ids() & insight_ids)
    hit_segments = _keyword_segments(segments, hits)
    _, after, _ = _admit(candidates, scope, segments, hit_segments, whole)
    removed = [s for s in segments if s.id in hit_segments or s.unit_id in whole]
    gone = candidates.allowed - after
    touched = sorted({s.unit_id for s in removed} | gone, key=lambda i: (by_id[i]["source"], i))

    by_origin: dict[str, int] = {}
    cwd_counts: dict[tuple[str, str], int] = {}
    by_project: dict[str, dict[str, int]] = {}
    for u in (by_id[i] for i in touched):
        by_origin[u["source"]] = by_origin.get(u["source"], 0) + 1
        if u["cwd"] is not None:
            cwd_counts[(u["cwd"], u["source"])] = cwd_counts.get((u["cwd"], u["source"]), 0) + 1
        elif u["source"] != dream.DREAM_SOURCE:
            group = by_project.setdefault(u["source"], {})
            group[_unit_group(u)] = group.get(_unit_group(u), 0) + 1
    matched = sorted(
        (s for s in removed if s.id in hit_segments or s.unit_id in hits.whole),
        key=lambda s: (by_id[s.unit_id]["source"], _unit_group(by_id[s.unit_id]), s.unit_id, s.first),
    )
    picked = [
        matched[i]
        for i in scope_topics.distinct(np.arange(len(matched)), [s.unit_id for s in matched], _titles(matched, by_id))
    ]

    def window(s: _Segment) -> str:
        at = sorted(i for i in hits.messages.get(s.unit_id, ()) if s.first <= i <= s.last)
        return hits.whole[s.unit_id] if s.unit_id in hits.whole else hits.messages[s.unit_id][at[0]]

    return {
        "keyword": keyword,
        "excluded": len(touched),
        "conversations_removed_whole": len(gone & {s.unit_id for s in segments}),
        "segments_removed": len(removed),
        "text_removed": _text_size(sum(s.chars for s in removed), sum(s.chars for s in segments)),
        "by_origin": dict(sorted(by_origin.items())),
        "by_directory": _aggregate_directories(cwd_counts, under=None),
        "by_project": by_project,
        "matched_directly": len({s.unit_id for s in matched}),
        "sample": [
            {
                "title": by_id[s.unit_id]["title"],
                "origin": by_id[s.unit_id]["source"],
                "where": _where(by_id[s.unit_id]),
                "date": by_id[s.unit_id]["date"].date().isoformat() if by_id[s.unit_id]["date"] else None,
                "position": "title or summary" if s.unit_id in hits.whole else _position(s),
                "window": window(s),
            }
            for s in _spread(picked, sample)
        ],
    }


def _meaning_report(
    con, text: str, segments: list[_Segment], by_id: dict[str, dict[str, Any]], total: int, sample: int
) -> dict[str, Any]:
    """What denying the meaning `text` would drop at each similarity level, with segments around the level."""
    ranked = [s for s in segments if s.vector is not None]
    if not ranked:
        raise SystemExit("no in-scope conversation has vectors yet: build the search index first (see skill-ops)")
    similarity = np.array([s.vector for s in ranked]) @ _embed_meaning(text)
    chars = np.array([s.chars for s in ranked])
    units, titles = [s.unit_id for s in ranked], _titles(ranked, by_id)
    levels = []
    for level in scope_topics.similarity_levels(similarity):
        at = similarity >= level
        picked = scope_topics.distinct(np.argsort(np.abs(similarity - level), kind="stable"), units, titles)[:sample]
        picked = picked[np.argsort(-similarity[picked], kind="stable")]
        excerpts = _excerpts(con, [ranked[i] for i in picked])
        levels.append(
            {
                "similarity": level,
                "at_or_above": {
                    "segments": int(at.sum()),
                    "conversations": len({units[i] for i in np.flatnonzero(at)}),
                    "text": _text_size(int(chars[at].sum()), total),
                },
                "sample": [
                    _segment_row(
                        ranked[i], by_id[units[i]], excerpts[ranked[i].id], similarity=round(float(similarity[i]), 3)
                    )
                    for i in picked
                ],
            }
        )
    return {"meaning": text, "without_vectors": len(segments) - len(ranked), "levels": levels}


def cmd_scope_test_deny(args: argparse.Namespace) -> int:
    """Dry run: per candidate keyword or meaning, which currently-in-scope segments it would drop. Reads only."""
    scope = {**_load_scope(args.owner), "deny_keywords": []}
    with clync.connect_pg() as con:
        candidates = _scope_candidates(con, scope)
        by_id = {u["unit_id"]: u for u in candidates.units}
        segments = _load_segments(con, candidates.conversations, with_vectors=bool(args.meanings))
        reports = [
            _deny_report(kw, _keyword_hits(con, kw), candidates, scope, segments, by_id, args.sample)
            for kw in args.keywords
        ]
        total = sum(s.chars for s in segments)
        meanings = [_meaning_report(con, m, segments, by_id, total, args.sample) for m in args.meanings]
    print(
        json.dumps(
            {
                "in_scope_units": len(candidates.allowed),
                "in_scope_text": _text_size(total, total),
                "keywords": reports,
                "meanings": meanings,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_scope_topics(args: argparse.Namespace) -> int:
    """Group the in-scope segments into topics and save the result as a proposal. Changes nothing shared."""
    scope = _load_scope(args.owner)
    with clync.connect_pg() as con:
        candidates = _scope_candidates(con, scope)
        by_id = {u["unit_id"]: u for u in candidates.conversations}
        segments = _load_segments(con, candidates.conversations, with_vectors=True)
        keyword_out = _keyword_segments(segments, candidates.hits)
        pool = [s for s in segments if s.id not in keyword_out]
        indexed = [s for s in pool if s.vector is not None]
        if not indexed:
            raise SystemExit("no in-scope conversation has vectors yet: build the search index first (see skill-ops)")
        matrix = np.array([s.vector for s in indexed])
        by_meaning = _meaning_hits(matrix, scope)
        rows, matrix = [s for s, hit in zip(indexed, by_meaning) if not hit], matrix[~by_meaning]
        if not rows:
            raise SystemExit("every segment with vectors is removed by a meaning rule")
        weights = np.array([s.chars for s in rows], dtype=float)
        item = scope_topics.collapse(matrix, weights)
        items = int(item.max()) + 1
        try:
            centres, thresholds = scope_topics.group(
                scope_topics.weighted_centres(matrix, weights, item, items), np.bincount(item, weights=weights), args.topics
            )
        except ValueError as err:
            raise SystemExit(f"--topics {args.topics}: {err}") from None
        nearest, similarity, fits = scope_topics.assign(matrix, centres, thresholds)
        unindexed = [s for s in pool if s.vector is None]
        total = int(weights.sum()) + sum(s.chars for s in unindexed)
        members = [np.flatnonzero(nearest == j) for j in range(args.topics)]
        order = sorted(range(args.topics), key=lambda j: (-weights[members[j]].sum(), j))
        units, titles = [s.unit_id for s in rows], _titles(rows, by_id)
        picked = {
            j: scope_topics.range_sample(
                scope_topics.distinct(members[j][np.argsort(-similarity[members[j]], kind="stable")], units, titles),
                args.sample,
            )
            for j in order
        }
        excerpts = _excerpts(con, [rows[i] for j in order for i in picked[j]])
    topics = []
    for topic_id, j in enumerate(order, 1):
        chars = int(weights[members[j]].sum())
        stray = members[j][~fits[members[j]]]
        by_origin: dict[str, int] = {}
        for i in members[j]:
            by_origin[by_id[units[i]]["source"]] = by_origin.get(by_id[units[i]]["source"], 0) + int(weights[i])
        topics.append(
            {
                "id": topic_id,
                "segments": len(members[j]),
                "conversations": len({units[i] for i in members[j]}),
                "text": _text_size(chars, total),
                "by_origin_text_share": {o: round(c / chars, 3) for o, c in sorted(by_origin.items())} if chars else {},
                "leftover_at_grouping": {
                    "segments": len(stray),
                    "text": _text_size(int(weights[stray].sum()), total),
                },
                "sample": [
                    _segment_row(
                        rows[i],
                        by_id[units[i]],
                        excerpts[rows[i].id],
                        similarity=round(float(similarity[i]), 3),
                        fits_topic=bool(fits[i]),
                    )
                    for i in picked[j]
                ],
                "threshold": float(thresholds[j]),
                "centroid": centres[j].tolist(),
            }
        )
    stray = np.flatnonzero(~fits)
    proposal = {
        "segments": len(rows),
        "conversations": len(set(units)),
        "text": _text_size(total, total),
        "collapsed_segments": len(rows) - items,
        "leftover_at_grouping": {"segments": len(stray), "text": _text_size(int(weights[stray].sum()), total)},
        "without_vectors": {
            "segments": len(unindexed),
            "conversations": len({s.unit_id for s in unindexed}),
            "text": _text_size(sum(s.chars for s in unindexed), total),
        },
        "topics": topics,
    }
    _write_private_json(_proposal_path(args.owner), proposal)
    shown = {**proposal, "topics": [{k: v for k, v in t.items() if k not in ("threshold", "centroid")} for t in topics]}
    print(json.dumps(shown, indent=2, ensure_ascii=False))
    print(
        f"Proposal saved to {_proposal_path(args.owner)}; nothing shared changed. Save the owner's decision with "
        f"`scope-topics-set --owner {args.owner} [--drop <id> ...]`."
    )
    return 0


def cmd_scope_topics_set(args: argparse.Namespace) -> int:
    """Save the topic decision: the topics named by --drop are out, every other topic of the proposal is approved."""
    scope = _load_scope(args.owner)
    path = _proposal_path(args.owner)
    if not path.exists():
        raise SystemExit(
            f"no topic proposal at {path}. Make one first: "
            f"uv run python cloud/deploy.py scope-topics --owner {args.owner} --topics <N>"
        )
    proposal = json.loads(path.read_text(encoding="utf-8"))
    if any("segments" not in t for t in proposal["topics"]):
        raise SystemExit(
            f"the topic proposal at {path} was made per conversation: run "
            f"`uv run python cloud/deploy.py scope-topics --owner {args.owner} --topics <N>` again"
        )
    known = {t["id"] for t in proposal["topics"]}
    if unknown := sorted(set(args.drop) - known):
        raise SystemExit(f"--drop names topic(s) {unknown}; the proposal has topics {sorted(known)}")
    scope["topics"] = [
        {
            "id": t["id"],
            "segments": t["segments"],
            "conversations": t["conversations"],
            "text_share": t["text"]["share"],
            "approved": t["id"] not in args.drop,
            "threshold": t["threshold"],
            "centroid": t["centroid"],
            "sample_titles": [s["title"] for s in _spread(t["sample"], TOPIC_SAMPLE_SAVED)],
        }
        for t in proposal["topics"]
    ]
    _write_private_json(_scope_path(args.owner), scope)
    print(json.dumps(_scope_view(scope)["topics"], indent=2, ensure_ascii=False))
    print(
        "Saved. The next push applies it: dropped topics are removed from the conversations that touch them, "
        "and segments lying far from every saved topic's bulk are held."
    )
    return 0


def _leftover_segments(resolved: _Resolved) -> list[_Segment]:
    return [s for s in resolved.segments if resolved.verdicts.get(s.id, {}).get("reason") == LEFTOVER]


def cmd_scope_leftovers(args: argparse.Namespace) -> int:
    """List the in-scope segments held back because they lie far from their topic's bulk. Reads only."""
    scope = _load_scope(args.owner)
    _require_topic_decision(scope, args.owner)
    with clync.connect_pg() as con:
        resolved = _resolve_scope(con, scope)
        by_id = {u["unit_id"]: u for u in resolved.candidates.conversations}
        held = _leftover_segments(resolved)
        held.sort(
            key=lambda s: (
                resolved.verdicts[s.id]["similarity"] is None,
                -(resolved.verdicts[s.id]["similarity"] or 0),
                s.id,
            )
        )
        if args.all:
            shown = held
        else:
            shown = [
                held[i] for i in scope_topics.distinct(np.arange(len(held)), [s.unit_id for s in held], _titles(held, by_id))
            ][: args.limit]
        excerpts = _excerpts(con, shown)
    per_conversation = Counter(s.unit_id for s in held)
    total = sum(s.chars for s in resolved.segments)
    print(
        json.dumps(
            {
                "leftovers": {
                    "segments": len(held),
                    "conversations": len(per_conversation),
                    "text": _text_size(sum(s.chars for s in held), total),
                },
                "shown": len(shown),
                "items": [
                    _segment_row(
                        s,
                        by_id[s.unit_id],
                        excerpts[s.id],
                        unit_id=s.unit_id,
                        leftover_segments_in_conversation=per_conversation[s.unit_id],
                        nearest_topic=resolved.verdicts[s.id]["topic"],
                        similarity=resolved.verdicts[s.id]["similarity"]
                        and round(resolved.verdicts[s.id]["similarity"], 3),
                        fits_at=resolved.verdicts[s.id]["fits_at"] and round(resolved.verdicts[s.id]["fits_at"], 3),
                    )
                    for s in shown
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        f"Settle one segment with `scope-decide --owner {args.owner} --include <segment>` or `--exclude <segment>`; "
        "every leftover segment of a conversation, leaving its other segments as they are, with "
        "`--include-leftovers <unit_id>` or `--exclude-leftovers <unit_id>`; a whole conversation with "
        "`--include <unit_id>` or `--exclude <unit_id>`. Run this again afterwards"
        + ("." if args.all else ": it shows one segment per conversation and title, or every segment with --all.")
    )
    return 0


def _leftover_decisions(scope: dict[str, Any], owner: str, settle: dict[str, str]) -> dict[str, str]:
    """Segment decisions for every leftover segment of each conversation in `settle` (unit id -> decision)."""
    _require_topic_decision(scope, owner)
    with clync.connect_pg() as con:
        resolved = _resolve_scope(con, scope)
    held: dict[str, list[str]] = {}
    for s in _leftover_segments(resolved):
        held.setdefault(s.unit_id, []).append(s.id)
    if none := sorted(set(settle) - set(held)):
        raise SystemExit(f"no leftover segments in conversation(s) {none}: see `scope-leftovers --owner {owner}`")
    return {segment_id: settle[unit_id] for unit_id in settle for segment_id in held[unit_id]}


def cmd_scope_decide(args: argparse.Namespace) -> int:
    """Save include or exclude decisions by conversation id or segment id; they win over the topic assignment."""
    import dream

    scope = _load_scope(args.owner)
    if both := sorted(set(args.include) & set(args.exclude)) + sorted(
        set(args.include_leftovers) & set(args.exclude_leftovers)
    ):
        raise SystemExit(f"{both} are in both an include and an exclude option")
    decisions = {**{i: "include" for i in args.include}, **{i: "exclude" for i in args.exclude}}
    settle = {**{i: "include" for i in args.include_leftovers}, **{i: "exclude" for i in args.exclude_leftovers}}
    if not decisions and not settle:
        raise SystemExit(
            "pass at least one --include, --exclude, --include-leftovers or --exclude-leftovers id"
        )
    leftover_decisions = _leftover_decisions(scope, args.owner, settle) if settle else {}
    parents = {i.rpartition("@")[0] for i in decisions}
    with clync.connect_pg() as con:
        existing = {
            r["unit_id"]
            for r in con.execute(
                "SELECT unit_id FROM units WHERE unit_id = ANY(%s) AND source <> %s",
                (sorted(set(decisions) | parents), dream.DREAM_SOURCE),
            )
        }
        conversations = set(decisions) & existing
        segment_ids = set(decisions) - conversations
        found = {
            s.id
            for s in _load_segments(
                con, [{"unit_id": u} for u in sorted({i.rpartition("@")[0] for i in segment_ids} & existing)], with_vectors=False
            )
        } & segment_ids
    if missing := sorted(segment_ids - found):
        raise SystemExit(f"no conversation or segment with id {missing} in the store")
    scope["conversation_decisions"].update({i: d for i, d in decisions.items() if i in conversations})
    scope["segment_decisions"].update({i: d for i, d in decisions.items() if i in found})
    scope["segment_decisions"].update(leftover_decisions)
    _write_private_json(_scope_path(args.owner), scope)
    print(
        json.dumps(
            {"conversations": scope["conversation_decisions"], "segments": scope["segment_decisions"]},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _remove_out_of_scope(
    *,
    owner: str,
    state: dict[str, Any],
    profile: str | None,
    desired: dict[str, list[scope_topics.Range]],
    batch_size: int,
) -> dict[str, int]:
    """Delete from the cloud copy every pushed unit outside `desired` and every pushed message range outside
    the unit's desired ranges (`unit_id -> ranges to keep`), recording each removal in the watermark once done.

    A unit pushed before ranges were recorded was pushed whole.
    """
    pushed = state.setdefault("pushed_units", {})
    pushed_ranges = state.setdefault("pushed_ranges", {})
    removed = {"units": 0, "messages": 0, "chunks": 0}

    def invoke(action: str, params: dict[str, Any]) -> Any:
        return share_client.invoke_share_lambda(
            state["lambda_arn"],
            action,
            params,
            profile=profile,
            region=state["region"],
            read_timeout=LAMBDA_TIMEOUT_SECS + 30,
        )["deleted"]

    stale = sorted(set(pushed) - set(desired))
    for i in range(0, len(stale), batch_size):
        batch = stale[i : i + batch_size]
        removed["units"] += int(invoke("delete_units", {"unit_ids": batch}))
        for unit_id in batch:
            del pushed[unit_id]
            pushed_ranges.pop(unit_id, None)
        _save_state(owner, state)

    gone = {
        unit_id: scope_topics.subtract_ranges(
            [tuple(r) for r in pushed_ranges.get(unit_id, [FULL_RANGE])], desired[unit_id]
        )
        for unit_id in sorted(set(pushed) & set(desired))
    }
    gone = {unit_id: ranges for unit_id, ranges in gone.items() if ranges}
    for i in range(0, len(gone), batch_size):
        batch = list(gone)[i : i + batch_size]
        deleted = invoke(
            "delete_ranges",
            {"ranges": [{"unit_id": u, "from_idx": f, "to_idx": last} for u in batch for f, last in gone[u]]},
        )
        for k in ("messages", "chunks"):
            removed[k] += int(deleted[k])
        for unit_id in batch:
            pushed_ranges[unit_id] = scope_topics.subtract_ranges(
                [tuple(r) for r in pushed_ranges.get(unit_id, [FULL_RANGE])], gone[unit_id]
            )
        _save_state(owner, state)
    return removed


def _scope_line(scope: dict[str, Any]) -> str:
    topics = scope["topics"]
    return (
        f"Scope: origins={scope['origins']} path_prefixes={scope['path_prefixes']} projects={scope['projects']} "
        f"accounts={scope['accounts']} deny_keywords={scope['deny_keywords']} "
        f"meaning_deny={[(r['text'], r['cutoff']) for r in scope['meaning_deny']]} "
        f"topics_approved={sum(t['approved'] for t in topics)} "
        f"topics_dropped={[t['id'] for t in topics if not t['approved']]}"
    )


def _wave_rows(con, ranges: dict[str, list[scope_topics.Range]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The messages and chunks inside `ranges` (unit id -> message ranges), as push sends them."""
    args = _range_args(ranges)
    msgs = con.execute(
        "SELECT m.unit_id, m.idx, m.sender, m.text, m.created_at FROM messages m "
        f"{_range_join('m', 'idx')} ORDER BY m.unit_id, m.idx",
        args,
    ).fetchall()
    chunks = con.execute(
        "SELECT c.chunk_id, c.unit_id, c.source, c.unit_name, c.sender, c.lang, c.msg_idx, c.chunk_idx, "
        "c.updated_at, c.repo, c.project_name, c.text, c.dense::text AS dense, c.sparse::text AS sparse "
        f"FROM chunks c {_range_join('c', 'msg_idx')}",
        args,
    ).fetchall()
    return msgs, chunks


def _load_pushable(owner: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The saved scope and deployment state a push needs, or the reason it refuses."""
    scope = _load_scope(owner)
    _require_topic_decision(scope, owner)
    state = _load_state(owner)
    if not state:
        raise SystemExit(f"no cloud deployment state for {owner!r} at {_state_path(owner)}")
    return scope, state


def _record_leftovers(owner: str, state: dict[str, Any], held: list[str], *, alert: bool) -> None:
    """Save the held leftover segment ids; with `alert`, tell the owner about those not held at the previous push."""
    new = sorted(set(held) - set(state.get("held_leftovers", [])))
    state["held_leftovers"] = sorted(held)
    _save_state(owner, state)
    if alert and new:
        clync.notify(
            clync.NOTIFY_WARN,
            f"clync share · {owner}",
            f"Not pushed until reviewed.\nRun: uv run python cloud/deploy.py scope-leftovers --owner {owner}",
            subtitle=f"{len(new)} new leftover(s) held ({len(held)} total)",
            group=f"clync-share-leftovers-{owner}",
            open_path=_sync_report_md_path(owner),
        )


def _sync_report_path(owner: str) -> Path:
    return DATA_HOME / f"share_last_sync_{owner}.json"


def _sync_report_md_path(owner: str) -> Path:
    return DATA_HOME / f"share_last_sync_{owner}.md"


def _verdict_class(v: dict[str, Any], topic_labels: dict[int, str] | None = None) -> tuple[str, str]:
    """(stable class key, human-readable reason) for one excluded segment verdict."""
    reason = v["reason"]
    if reason == BY_TOPIC:
        tid = v.get("topic")
        hint = f" — e.g. {topic_labels[tid]}" if topic_labels and tid in topic_labels else ""
        return f"topic:{tid}", f"Dropped topic #{tid} (excluded by saved topic decision{hint})"
    if reason == BY_MEANING:
        rule = v.get("meaning_rule") or "rule"
        return f"meaning:{rule}", f"Meaning deny rule {rule!r}"
    if reason == BY_KEYWORD:
        kw = v.get("keyword")
        if kw:
            return f"keyword:{kw}", f"Keyword deny-list match {kw!r}"
        return "keyword", "Keyword deny-list match"
    if reason == BY_DECISION:
        return "decision", "Explicit owner exclude decision"
    if reason == LEFTOVER:
        if v.get("similarity") is None:
            return "leftover:unindexed", "Leftover — no search vectors yet (held until indexed or decided)"
        return "leftover:far", "Leftover — far from every approved topic (held until decided)"
    return reason, reason


def _structural_reason(u: dict[str, Any], scope: dict[str, Any]) -> tuple[str, str]:
    """Why a raw unit was excluded by structural allow-lists (origin, directory, account, project)."""
    src = u["source"]
    if not scope:
        return "allowlist", "Outside structural allow-lists"
    if src not in scope.get("origins", []):
        return f"origin:{src}", f"Origin `{src}` is not in allowed origins"
    cwd = u.get("cwd")
    if cwd is not None:
        return f"directory:{src}", f"Working directory outside allowed path prefixes (`{src}`)"
    allowed_accounts = scope.get("accounts", {}).get(src)
    if allowed_accounts is not None and u.get("org_uuid") not in allowed_accounts:
        acct = u.get("org_uuid") or "(none)"
        return f"account:{src}:{acct}", f"Account `{acct}` not in allowed `{src}` accounts"
    allowed_projects = scope.get("projects", {}).get(src)
    if allowed_projects is not None and u.get("project_name") not in allowed_projects:
        proj = u.get("project_name") or "(no project)"
        return f"project:{src}:{proj}", f"Project `{proj}` not in allowed `{src}` projects"
    return "allowlist", "Outside structural allow-lists"


def _sync_report(resolved: _Resolved, removed: dict[str, int]) -> dict[str, Any]:
    """What a push held back and why: classes, counts, titles, origins, and thread IDs, never conversation text."""
    import dream

    candidates = resolved.candidates
    scope = resolved.scope
    topic_labels = {
        t["id"]: ", ".join(t.get("sample_titles", [])[:2])
        for t in scope.get("topics", [])
        if t.get("sample_titles")
    }
    raw = {u["unit_id"]: u for u in candidates.units if u["source"] != dream.DREAM_SOURCE}
    insights_out = sum(
        1 for u in candidates.units if u["source"] == dream.DREAM_SOURCE and u["unit_id"] not in resolved.in_scope
    )
    unit_verdicts: dict[str, list[dict[str, Any]]] = {}
    for s in resolved.segments:
        if s.id in resolved.verdicts:
            unit_verdicts.setdefault(s.unit_id, []).append(resolved.verdicts[s.id])

    structural_classes: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str, tuple[str, ...]], list[str]] = {}
    classes: dict[str, dict[str, Any]] = {}
    total_excluded = 0
    for unit_id, u in raw.items():
        if unit_id not in candidates.allowed:
            skey, sdesc = _structural_reason(u, scope)
            scls = structural_classes.setdefault(
                skey, {"class": skey, "reason": sdesc, "conversations": 0, "origin": u["source"]}
            )
            scls["conversations"] += 1
            continue
        if unit_id not in resolved.in_scope:
            vs = unit_verdicts.get(unit_id, [])
            if unit_id in candidates.keyword_denied:
                why = {BY_KEYWORD}
                kw = candidates.hits.whole_keywords.get(unit_id)
                ckey = f"keyword:whole:{kw}" if kw else "keyword:whole"
                cdesc = (
                    f"Keyword deny-list match {kw!r} in title or summary"
                    if kw
                    else "Keyword deny-list match in title or summary"
                )
                fn = True
            else:
                why = {v["reason"] for v in vs}
                primary = vs[0] if vs else {"reason": "unknown"}
                ckey, cdesc = _verdict_class(primary, topic_labels)
                fn = bool(why & POSSIBLE_FALSE_NEGATIVE)
            key = (u["title"] or unit_id, u["source"], tuple(sorted(why)))
            grouped.setdefault(key, []).append(unit_id)
            total_excluded += 1

            cls = classes.setdefault(
                ckey,
                {
                    "class": ckey,
                    "reason": cdesc,
                    "possible_false_negative": fn,
                    "conversations": 0,
                    "items": [],
                },
            )
            cls["conversations"] += 1
            cls["items"].append(
                {
                    "title": u["title"] or unit_id,
                    "origin": u["source"],
                    "unit_id": unit_id,
                }
            )

    cap = SYNC_REPORT_LIST_MAX
    class_list: list[dict[str, Any]] = []
    for cls in classes.values():
        by_title: dict[tuple[str, str], list[str]] = {}
        for it in cls["items"]:
            by_title.setdefault((it["title"], it["origin"]), []).append(it["unit_id"])
        collapsed = [
            {
                "title": title,
                "origin": origin,
                "count": len(uids),
                "unit_id": uids[0],
                "sample_unit_ids": uids[:3],
            }
            for (title, origin), uids in by_title.items()
        ]
        collapsed.sort(key=lambda e: (-e["count"], e["title"]))
        class_list.append(
            {
                "class": cls["class"],
                "reason": cls["reason"],
                "possible_false_negative": cls["possible_false_negative"],
                "conversations": cls["conversations"],
                "distinct_titles": len(collapsed),
                "listed": collapsed[:cap],
            }
        )
    class_list.sort(key=lambda c: (not c["possible_false_negative"], -c["conversations"], c["class"]))
    structural_list = sorted(structural_classes.values(), key=lambda c: (-c["conversations"], c["class"]))

    excluded = [
        {
            "title": title,
            "origin": origin,
            "reasons": list(why_t),
            "count": len(uids),
            "unit_id": uids[0],
            "possible_false_negative": bool(set(why_t) & POSSIBLE_FALSE_NEGATIVE),
        }
        for (title, origin, why_t), uids in grouped.items()
    ]
    excluded.sort(key=lambda e: (not e["possible_false_negative"], -e["count"], e["title"]))
    leftovers = []
    for s in sorted(_leftover_segments(resolved), key=lambda s: s.id):
        v = resolved.verdicts[s.id]
        if v.get("similarity") is None:
            why_held = "no search vectors yet"
        else:
            why_held = f"nearest topic #{v['topic']} (sim={v['similarity']:.3f} < fits_at={v['fits_at']:.3f})"
        leftovers.append(
            {
                "segment": s.id,
                "unit_id": s.unit_id,
                "title": raw[s.unit_id]["title"] or s.unit_id,
                "origin": raw[s.unit_id]["source"],
                "why": why_held,
                "possible_false_negative": True,
            }
        )
    allowed = candidates.allowed & raw.keys()
    whole_by_keyword = len(candidates.keyword_denied & allowed)
    return {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "units": {
            "in_scope": len(resolved.in_scope),
            "out_of_scope": len(candidates.units) - len(resolved.in_scope),
            "out_of_scope_by_reason": {
                "outside_allow_lists": len(raw) - len(allowed),
                "excluded_whole_by_keyword": whole_by_keyword,
                "every_segment_excluded": total_excluded - whole_by_keyword,
                "insights_not_shared": insights_out,
            },
        },
        "segments_excluded_by_reason": dict(Counter(v["reason"] for v in resolved.verdicts.values())),
        "leftovers_held": len(leftovers),
        "removed_from_cloud": removed,
        "structural_exclusions": structural_list,
        "exclusion_classes": class_list,
        "excluded_conversations": {"total": total_excluded, "listed": excluded[:cap]},
        "held_leftovers": {"total": len(leftovers), "listed": leftovers[:cap]},
    }


def _md_cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _format_sync_report(owner: str, report: dict[str, Any]) -> str:
    units, removed = report["units"], report["removed_from_cloud"]
    out_by = units["out_of_scope_by_reason"]
    lines = [
        f"# clync share sync report — `{owner}`",
        "",
        f"Synced at `{report['written_at']}`.",
        "",
        "| Metric | Count | Notes |",
        "|---|---:|---|",
        f"| In scope (shared) | {units['in_scope']:,} | Conversations eligible for the share |",
        f"| Outside allow-lists | {out_by['outside_allow_lists']:,} | Excluded by origin, directory prefix, project, or account rules |",
        f"| Excluded whole by keyword | {out_by['excluded_whole_by_keyword']:,} | Title or summary matched a deny keyword |",
        f"| Every segment excluded | {out_by['every_segment_excluded']:,} | Dropped by topic, meaning rule, leftover hold, or owner decision |",
        f"| Local insights not shared | {out_by['insights_not_shared']:,} | Dream insights remain local-only unless admitted |",
        f"| Held leftover segments | {report['leftovers_held']:,} | Far from every approved topic or not yet indexed |",
        f"| Removed from cloud copy | {removed['units']:,} | Also {removed['messages']:,} msgs, {removed['chunks']:,} chunks |",
        "",
    ]

    structural = report.get("structural_exclusions") or []
    if structural:
        lines.extend(
            [
                "## Structural allow-list exclusions (by class)",
                "",
                "| Class | Source | Why excluded | Conversations |",
                "|---|---|---|---:|",
            ]
        )
        for sc in structural:
            lines.append(
                f"| `{sc['class']}` | `{sc['origin']}` | {_md_cell(sc['reason'])} | {sc['conversations']:,} |"
            )
        lines.append("")

    lines.extend(["## Content-rule exclusions (by class)", ""])
    classes = report.get("exclusion_classes") or []
    if not classes:
        lines.append("_No in-scope candidates were excluded by content rules._")
        lines.append("")
    for cls in classes:
        fn_tag = f" {SYNC_REPORT_FN_TAG}" if cls["possible_false_negative"] else ""
        lines.append(
            f"### `{cls['class']}` — {cls['reason']} ({cls['conversations']:,} conversations){fn_tag}"
        )
        lines.append("")
        lines.append("| Title | Source | Thread ID | Count |")
        lines.append("|---|---|---|---:|")
        for e in cls["listed"]:
            uid = f"`{e['unit_id']}`" if e["count"] == 1 else f"`{e['unit_id']}` (+{e['count'] - 1} more)"
            lines.append(f"| {_md_cell(e['title'])} | `{e['origin']}` | {uid} | {e['count']:,} |")
        if cls["distinct_titles"] > len(cls["listed"]):
            lines.append(f"\n_Showing {len(cls['listed'])} of {cls['distinct_titles']} distinct titles in this class._")
        lines.append("")

    held = report["held_leftovers"]
    lines.append(f"## Held leftovers ({len(held['listed'])} of {held['total']} shown) {SYNC_REPORT_FN_TAG}")
    lines.append("")
    if not held["listed"]:
        lines.append("_None._")
    else:
        lines.append("| Title | Source | Thread ID | Segment | Why held |")
        lines.append("|---|---|---|---|---|")
        for e in held["listed"]:
            uid = e.get("unit_id") or e["segment"].partition("@")[0]
            why_held = e.get("why") or "far from every approved topic"
            lines.append(
                f"| {_md_cell(e['title'])} | `{e['origin']}` | `{uid}` | `{e['segment']}` | {_md_cell(why_held)} {SYNC_REPORT_FN_TAG} |"
            )

    lines.extend(
        [
            "",
            "## Review commands",
            "",
            "```sh",
            f"uv run python cloud/deploy.py scope-leftovers --owner {owner}",
            f"uv run python cloud/deploy.py scope-decide --owner {owner} --include <thread-id>   # or --exclude <thread-id>",
            f"uv run python cloud/deploy.py scope-topics-set --owner {owner} --drop <topic-id>",
            "```",
        ]
    )
    return "\n".join(lines)


def _record_sync(owner: str, resolved: _Resolved, removed: dict[str, int], *, announce: bool) -> None:
    """Save the sync report (JSON + clickable Markdown) and announce a concise macOS notification."""
    report = _sync_report(resolved, removed)
    _write_private_json(_sync_report_path(owner), report)
    report_md = _sync_report_md_path(owner)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(_format_sync_report(owner, report) + "\n", encoding="utf-8")
    os.chmod(report_md, 0o600)
    stale_txt = DATA_HOME / f"share_last_sync_{owner}.txt"
    if stale_txt.exists():
        stale_txt.unlink()
    if announce:
        in_scope = report["units"]["in_scope"]
        out_scope = report["units"]["out_of_scope"]
        leftovers = report["leftovers_held"]
        removed_units = removed["units"]
        parts = [f"{out_scope:,} excluded"]
        if leftovers:
            parts.append(f"{leftovers:,} leftover(s) held")
        if removed_units:
            parts.append(f"{removed_units:,} removed")
        clync.notify(
            clync.NOTIFY_OK,
            f"clync share · {owner}",
            f"{' · '.join(parts)}\nClick to open the sync report (.md).",
            subtitle=f"Synced · {in_scope:,} in scope",
            group=f"clync-share-sync-{owner}",
            open_path=report_md,
        )


def cmd_sync_report(args: argparse.Namespace) -> int:
    path = _sync_report_path(args.owner)
    if not path.exists():
        raise SystemExit(f"no sync report for {args.owner!r} at {path}: a push writes one")
    print(_format_sync_report(args.owner, json.loads(path.read_text(encoding="utf-8"))))
    return 0


def _push_profile(args: argparse.Namespace, state: dict[str, Any]) -> str | None:
    """The AWS profile a push runs as: the one named, else for the daily job the push-only identity, else the owner's."""
    if args.profile:
        return args.profile
    if args.scheduled:
        if "push_profile" not in state:
            raise SystemExit(
                f"the daily push has no push profile for {args.owner!r}: run "
                f"`uv run python cloud/deploy.py daily-push-on --owner {args.owner} --push-profile <profile>`"
            )
        return state["push_profile"]
    return share_client.resolve_profile_for_account(state["account_id"])


def cmd_daily_push_on(args: argparse.Namespace) -> int:
    _, state = _load_pushable(args.owner)  # what a push would refuse for, refused now
    if not clync.PLIST_PATH.exists():
        raise SystemExit(f"the daily sync is not installed at {clync.PLIST_PATH}, so nothing would run the push: run `clync install` first")
    if "push_user_arn" not in state:
        raise SystemExit(f"{args.owner!r} was deployed without a push identity: run `deploy` again with --push-user-arn (docs/share.md)")
    caller = boto3.Session(profile_name=args.push_profile).client("sts").get_caller_identity()["Arn"]
    if caller != state["push_user_arn"]:
        raise SystemExit(f"profile {args.push_profile!r} is {caller}, not the push identity {state['push_user_arn']}")
    state["push_profile"] = args.push_profile
    _save_state(args.owner, state)
    clync.set_share_push(args.owner, True)
    print(
        f"The daily sync now pushes {args.owner}'s share after it syncs as profile {args.push_profile!r}, with the "
        f"saved scope, topic decision and leftover hold. New leftovers raise an alert, every push writes a report "
        f"(`sync-report --owner {args.owner}`), and a failed push fails the job. Turn it off with "
        f"`uv run python cloud/deploy.py daily-push-off --owner {args.owner}`."
    )
    return 0


def cmd_daily_push_off(args: argparse.Namespace) -> int:
    clync.set_share_push(args.owner, False)
    print(f"The daily sync no longer pushes {args.owner}'s share. `push --owner {args.owner}` still pushes by hand.")
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    scope, state = _load_pushable(args.owner)

    profile = _push_profile(args, state)
    with clync.connect_pg() as con:
        resolved = _resolve_scope(con, scope)
        in_scope = resolved.in_scope
        held = Counter(v["reason"] for v in resolved.verdicts.values())
        removed = _remove_out_of_scope(
            owner=args.owner,
            state=state,
            profile=profile,
            desired=resolved.kept_ranges,
            batch_size=max(1, int(args.units_per_wave)),
        )
        total_chars = sum(s.chars for s in resolved.segments)
        pushed_chars = sum(s.chars for s in resolved.segments if s.id not in resolved.verdicts)
        print(_scope_line(scope), flush=True)
        print(
            f"Units: {len(in_scope)} in scope, {len(resolved.candidates.units) - len(in_scope)} out of scope "
            f"({resolved.unknown_provenance} insights excluded for unknown provenance, "
            f"{len(resolved.candidates.allowed - resolved.candidates.kept)} excluded whole by the keyword deny-list, "
            f"the rest with every segment excluded), {removed['units']} units, {removed['messages']} messages and "
            f"{removed['chunks']} chunks of excluded segments removed from the cloud copy.",
            flush=True,
        )
        print(
            f"Segments: {len(resolved.segments) - len(resolved.verdicts)} of {len(resolved.segments)} pushed "
            f"({pushed_chars} of {total_chars} characters, about {pushed_chars // CHARS_PER_TOKEN} tokens); excluded: "
            f"{held[BY_KEYWORD]} by keyword, {held[BY_MEANING]} by a meaning rule, {held[BY_TOPIC]} dropped by topic, "
            f"{held[BY_DECISION]} by decision, {held[LEFTOVER]} held as leftover.",
            flush=True,
        )
        if held[LEFTOVER]:
            print(
                f"{held[LEFTOVER]} segment(s) lie far from every saved topic and are not pushed until reviewed: "
                f"uv run python cloud/deploy.py scope-leftovers --owner {args.owner}",
                flush=True,
            )
        unit_sql = (
            "SELECT unit_id, kind, source, title, summary, model, project_uuid, project_name, "
            "repo, worktree, git_branch, updated_at FROM units ORDER BY updated_at DESC NULLS LAST"
        )
        units = [u for u in con.execute(unit_sql).fetchall() if u["unit_id"] in in_scope]
        if args.limit_units:
            units = units[: int(args.limit_units)]
        if args.include_dream:
            dream_units = con.execute(
                "SELECT unit_id, kind, source, title, summary, model, project_uuid, project_name, "
                "repo, worktree, git_branch, updated_at FROM units WHERE source = 'dream'"
            ).fetchall()
            seen_u = {u["unit_id"] for u in units}
            for du in dream_units:
                if du["unit_id"] in in_scope and du["unit_id"] not in seen_u:
                    units.append(du)
                    seen_u.add(du["unit_id"])

        reset = args.full and not args.limit_units
        pushed_units: dict[str, str] = {} if reset else dict(state.get("pushed_units") or {})
        pushed_ranges: dict[str, list[scope_topics.Range]] = {} if reset else dict(state.get("pushed_ranges") or {})
        changed = {u["unit_id"] for u in _filter_changed_units(units, pushed_units, full=bool(args.full))}
        to_push = {
            u["unit_id"]: resolved.kept_ranges[u["unit_id"]]
            if u["unit_id"] in changed
            else scope_topics.subtract_ranges(
                resolved.kept_ranges[u["unit_id"]], [tuple(r) for r in pushed_ranges.get(u["unit_id"], [FULL_RANGE])]
            )
            for u in units
        }
        units = [u for u in units if to_push[u["unit_id"]]]
        if not units:
            _record_leftovers(
                args.owner, state, sorted(s.id for s in _leftover_segments(resolved)), alert=args.scheduled
            )
            _record_sync(args.owner, resolved, removed, announce=args.scheduled)
            print("Up to date (0 changed units; pass --full to force re-push).", flush=True)
            return 0

        session = boto3.Session(profile_name=profile, region_name=state["region"])
        kms = session.client("kms")
        dk_plain = kms.decrypt(
            KeyId=state["kms_key_arn"],
            CiphertextBlob=base64.b64decode(state["data_key_ct_b64"]),
            EncryptionContext={"clync_owner": args.owner},
        )["Plaintext"]
        cipher = ClyncCipher(dk_plain)

        batch_size = max(500, int(args.batch_records))
        unit_chunk_size = max(1, int(args.units_per_wave))
        concurrency = max(1, int(args.concurrency))
        total_ingested = {"units": 0, "messages": 0, "chunks": 0}
        drop_hnsw_first = _should_drop_hnsw(
            full=bool(args.full),
            limit_units=args.limit_units,
            pushed_units=pushed_units,
            pending_count=len(units),
        )
        n_waves = (len(units) + unit_chunk_size - 1) // unit_chunk_size
        t_start = time.perf_counter()
        print(
            f"Pushing {len(units)} changed unit(s) in {n_waves} wave(s) "
            f"(profile={profile or 'default'}, concurrency={concurrency}, drop_hnsw={drop_hnsw_first})...",
            flush=True,
        )

        if drop_hnsw_first:
            share_client.invoke_share_lambda(
                state["lambda_arn"],
                "ingest",
                {"drop_hnsw": True, "ensure_hnsw": False},
                profile=profile,
                region=state["region"],
                read_timeout=LAMBDA_TIMEOUT_SECS + 30,
            )

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for w_idx in range(n_waves):
                w_units = units[w_idx * unit_chunk_size : (w_idx + 1) * unit_chunk_size]
                msgs, chunks = _wave_rows(con, {u["unit_id"]: to_push[u["unit_id"]] for u in w_units})
                unit_recs, msg_recs, chunk_recs = _encrypt_unit_group(cipher, w_units, msgs, chunks)

                # Ingest units first so FK references exist before child batches run.
                unit_ing = _upload_and_ingest_batch(
                    owner=args.owner,
                    profile=profile,
                    region=state["region"],
                    bucket=state["staging_bucket"],
                    lambda_arn=state["lambda_arn"],
                    tag=f"w{w_idx:03d}-units",
                    batch=unit_recs,
                )
                for k in total_ingested:
                    total_ingested[k] += unit_ing.get(k, 0)

                msg_batches = [msg_recs[i : i + batch_size] for i in range(0, len(msg_recs), batch_size)]
                chunk_batches = [chunk_recs[i : i + batch_size] for i in range(0, len(chunk_recs), batch_size)]

                # Messages have no HNSW index so always ingest in parallel; chunks parallelize
                # only when HNSW indexes are dropped (live HNSW writers contend on graph locks).
                msg_futs = [
                    pool.submit(
                        _upload_and_ingest_batch,
                        owner=args.owner,
                        profile=profile,
                        region=state["region"],
                        bucket=state["staging_bucket"],
                        lambda_arn=state["lambda_arn"],
                        tag=f"w{w_idx:03d}-m{b_idx:03d}",
                        batch=batch,
                    )
                    for b_idx, batch in enumerate(msg_batches)
                ]
                if drop_hnsw_first:
                    chunk_futs = [
                        pool.submit(
                            _upload_and_ingest_batch,
                            owner=args.owner,
                            profile=profile,
                            region=state["region"],
                            bucket=state["staging_bucket"],
                            lambda_arn=state["lambda_arn"],
                            tag=f"w{w_idx:03d}-c{b_idx:03d}",
                            batch=batch,
                        )
                        for b_idx, batch in enumerate(chunk_batches)
                    ]
                    for fut in msg_futs + chunk_futs:
                        ing = fut.result()
                        for k in total_ingested:
                            total_ingested[k] += ing.get(k, 0)
                else:
                    for fut in msg_futs:
                        ing = fut.result()
                        for k in total_ingested:
                            total_ingested[k] += ing.get(k, 0)
                    for b_idx, batch in enumerate(chunk_batches):
                        ing = _upload_and_ingest_batch(
                            owner=args.owner,
                            profile=profile,
                            region=state["region"],
                            bucket=state["staging_bucket"],
                            lambda_arn=state["lambda_arn"],
                            tag=f"w{w_idx:03d}-c{b_idx:03d}",
                            batch=batch,
                        )
                        for k in total_ingested:
                            total_ingested[k] += ing.get(k, 0)

                for u in w_units:
                    pushed_units[u["unit_id"]] = u["updated_at"].isoformat() if u.get("updated_at") else ""
                    pushed_ranges[u["unit_id"]] = resolved.kept_ranges[u["unit_id"]]
                state["pushed_units"] = pushed_units
                state["pushed_ranges"] = pushed_ranges
                state["last_push_at"] = datetime.now(timezone.utc).isoformat()
                _save_state(args.owner, state)
                print(
                    f"  wave {w_idx + 1}/{n_waves}: +{len(w_units)} units, +{len(msgs)} msgs, +{len(chunks)} chunks "
                    f"({1 + len(msg_batches) + len(chunk_batches)} batch(es), elapsed {time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

        share_client.invoke_share_lambda(
            state["lambda_arn"],
            "ingest",
            {"ensure_hnsw": True},
            profile=profile,
            region=state["region"],
            read_timeout=LAMBDA_TIMEOUT_SECS + 30,
        )
        _record_leftovers(
            args.owner, state, sorted(s.id for s in _leftover_segments(resolved)), alert=args.scheduled
        )
        _record_sync(args.owner, resolved, removed, announce=args.scheduled)
    print(f"Push complete in {time.perf_counter() - t_start:.1f}s:", json.dumps(total_ingested), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy and push per-owner clync-share stack on AWS")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dep = sub.add_parser("deploy", help="hosting account: share Lambda, KMS key, staging bucket, tamper alert")
    p_dep.add_argument("--owner", required=True, help="owner short slug (e.g. alice)")
    p_dep.add_argument("--region", required=True, help="also the region of the db-proxy Lambda")
    p_dep.add_argument("--profile", help="AWS profile in the hosting account")
    p_dep.add_argument(
        "--tag", dest="tags", action="append", default=[], metavar="KEY=VALUE",
        help="extra tag on every taggable resource (repeatable)",
    )
    p_dep.add_argument("--env-label", default="dev")
    p_dep.add_argument("--asker-account-id", required=True, help="AWS account whose callers may ask this share")
    p_dep.add_argument("--data-account-id", required=True, help="AWS account that holds the database and db-proxy Lambda")
    p_dep.add_argument("--owner-user-ids", required=True, help="comma-separated owner aws:userid values")
    p_dep.add_argument("--owner-role-arns", required=True, help="comma-separated owner IAM role ARNs for KMS policy")
    p_dep.add_argument(
        "--push-user-arn", required=True, help="ARN of the existing push-only IAM user in this account (docs/share.md)"
    )
    p_dep.add_argument("--allowed-role-prefixes", required=True, help="comma-separated caller STS ARN prefixes for read-only ask")
    p_dep.add_argument("--staging-bucket", default="")
    p_dep.add_argument("--log-forwarder-arn", default="", help="Lambda ARN to subscribe both log groups to")
    p_dep.add_argument("--bedrock-region", required=True, help="region whose Bedrock invocation logging is off")
    p_dep.add_argument("--bedrock-model-id", required=True)
    p_dep.add_argument("--model-onnx", default=str(DATA_HOME / "bench/onnx/bge_m3_int8_dense_sparse.onnx"))
    p_dep.add_argument("--tokenizer-json", default="")
    p_dep.add_argument("--skip-image-build", action="store_true")
    p_dep.add_argument("--disable-share", action="store_true")
    p_dep.add_argument("--disable-owner", action="store_true")

    p_data = sub.add_parser("deploy-data", help="data account: the owner's db-proxy Lambda inside the database VPC")
    p_data.add_argument("--owner", required=True, help="owner short slug (same as deploy)")
    p_data.add_argument("--region", required=True, help="same region as deploy")
    p_data.add_argument("--profile", help="AWS profile in the data account")
    p_data.add_argument(
        "--tag", dest="tags", action="append", default=[], metavar="KEY=VALUE",
        help="extra tag on every taggable resource (repeatable)",
    )
    p_data.add_argument("--share-role-arn", required=True, help="share role ARN printed by deploy; the only caller allowed")
    p_data.add_argument("--vpc-id", required=True)
    p_data.add_argument("--subnets", required=True, help="comma-separated private subnet IDs")
    p_data.add_argument("--rds-sg-id", required=True, help="RDS security group ID to authorize 5432 from the proxy SG")
    p_data.add_argument("--db-host", required=True)
    p_data.add_argument("--db-port", type=int, default=5432)
    p_data.add_argument("--db-name", default="clync")
    p_data.add_argument("--db-user", default="")
    p_data.add_argument("--db-resource-id", required=True, help="Aurora DbClusterResourceId for rds-db:connect IAM")

    p_survey = sub.add_parser(
        "scope-survey",
        help="print JSON unit counts per origin, working directory, and web-chat account and project "
        "(counts, paths, names and ids only)",
    )
    p_survey.add_argument("--under", help="list the directories one level below this one (default: below the home directory)")

    p_scope = sub.add_parser("scope-set", help="replace the owner's share scope (what push may send)")
    p_scope.add_argument("--owner", required=True)
    p_scope.add_argument("--origin", dest="origins", action="append", default=[], help="allowed origin (repeatable)")
    p_scope.add_argument(
        "--path-prefix", dest="path_prefixes", action="append", default=[],
        help="allowed working-directory prefix, ~ expanded (repeatable; / allows every directory)",
    )
    p_scope.add_argument(
        "--project", dest="projects", action="append", nargs=2, default=[], metavar=("ORIGIN", "NAME"),
        help="share only this project of a web-chat origin (repeatable; quote a name with spaces)",
    )
    p_scope.add_argument(
        "--account", dest="accounts", action="append", nargs=2, default=[], metavar=("ORIGIN", "ID"),
        help="share only this account of a web-chat origin that records one (repeatable; ids from scope-survey)",
    )
    p_scope.add_argument(
        "--deny", action="append", default=[], metavar="KEYWORD",
        help="exclude every unit with this word in its title, summary or any message, case-insensitive "
        "(repeatable; test it first with scope-test-deny)",
    )
    p_scope.add_argument(
        "--deny-meaning", action="append", nargs=2, default=[], metavar=("TEXT", "CUTOFF"),
        help="exclude every conversation whose similarity to this described meaning is at or above the cut-off "
        "(repeatable; test the cut-off first with scope-test-deny --meaning)",
    )

    p_test = sub.add_parser(
        "scope-test-deny",
        help="dry run: show what candidate deny keywords or meanings would drop from the owner's scope, with "
        "conversation samples (changes nothing)",
    )
    p_test.add_argument("--owner", required=True)
    p_test.add_argument("--keyword", dest="keywords", action="append", default=[], help="candidate keyword (repeatable)")
    p_test.add_argument(
        "--meaning", dest="meanings", action="append", default=[],
        help="candidate meaning, a short description (repeatable); counts per similarity level, with samples around each",
    )
    p_test.add_argument("--sample", type=int, default=DENY_SAMPLE_DEFAULT, help="conversations shown per keyword, and around each level")

    p_show = sub.add_parser("scope-show", help="print the owner's current share scope")
    p_show.add_argument("--owner", required=True)

    p_topics = sub.add_parser(
        "scope-topics",
        help="group the in-scope conversations into topics by meaning and save the result as a proposal "
        "(prints conversation titles; changes nothing shared)",
    )
    p_topics.add_argument("--owner", required=True)
    p_topics.add_argument("--topics", type=int, required=True, metavar="N", help="number of topics")
    p_topics.add_argument("--sample", type=int, default=TOPIC_SAMPLE_DEFAULT, help="titles shown per topic, centre to edge")

    p_topics_set = sub.add_parser(
        "scope-topics-set",
        help="save the topic decision from the latest proposal: --drop topics are out, every other topic is approved",
    )
    p_topics_set.add_argument("--owner", required=True)
    p_topics_set.add_argument("--drop", type=int, action="append", default=[], metavar="ID", help="topic id to drop (repeatable)")

    p_left = sub.add_parser(
        "scope-leftovers",
        help="list segments that fit no saved topic well and are held back from push (prints titles)",
    )
    p_left.add_argument("--owner", required=True)
    shown = p_left.add_mutually_exclusive_group()
    shown.add_argument("--limit", type=int, default=LEFTOVER_LIMIT_DEFAULT, help="most listed, closest first, one per conversation and title")
    shown.add_argument("--all", action="store_true", help="list every leftover segment, not one per conversation and title")

    p_decide = sub.add_parser(
        "scope-decide",
        help="include or exclude conversations or segments by id; this wins over the topic assignment",
    )
    p_decide.add_argument("--owner", required=True)
    p_decide.add_argument("--include", action="append", default=[], metavar="ID", help="conversation or segment to include (repeatable)")
    p_decide.add_argument("--exclude", action="append", default=[], metavar="ID", help="conversation or segment to exclude (repeatable)")
    p_decide.add_argument(
        "--include-leftovers", action="append", default=[], metavar="UNIT_ID",
        help="include every leftover segment of this conversation and nothing else of it (repeatable)",
    )
    p_decide.add_argument(
        "--exclude-leftovers", action="append", default=[], metavar="UNIT_ID",
        help="exclude every leftover segment of this conversation and nothing else of it (repeatable)",
    )

    p_push = sub.add_parser("push", help="encrypt local clync store and push deltas to cloud Lambda")
    p_push.add_argument("--owner", required=True)
    p_push.add_argument("--profile", help="AWS profile in the hosting account (must match owner KMS key policy)")
    p_push.add_argument("--limit-units", type=int, default=0, help="optional cap on most recent units to push")
    p_push.add_argument("--include-dream", action="store_true", help="always include dream insight units")
    p_push.add_argument("--full", action="store_true", help="ignore local push watermark and re-push selected units")
    p_push.add_argument("--batch-records", type=int, default=4000)
    p_push.add_argument("--units-per-wave", type=int, default=500)
    p_push.add_argument("--concurrency", type=int, default=6)
    p_push.add_argument("--scheduled", action="store_true", help="alert on leftovers held for the first time (the daily sync passes this)")

    p_daily_on = sub.add_parser(
        "daily-push-on", help="have the daily sync push the owner's share after it syncs (needs a scope and a topic decision)"
    )
    p_daily_on.add_argument("--owner", required=True)
    p_daily_on.add_argument(
        "--push-profile", required=True, help="AWS profile of the push-only IAM user the daily push runs as (docs/share.md)"
    )
    p_sync_report = sub.add_parser("sync-report", help="print what the owner's last push held back and why")
    p_sync_report.add_argument("--owner", required=True)
    p_daily_off = sub.add_parser("daily-push-off", help="stop the daily sync pushing the owner's share")
    p_daily_off.add_argument("--owner", required=True)

    p_slack = sub.add_parser("deploy-slack", help="deploy the owner's Slack Twin Mind webhook Lambda and Function URL")
    p_slack.add_argument("--owner", required=True)
    p_slack.add_argument("--profile", help="AWS profile in the owner's hosting account")
    p_slack.add_argument("--signing-secret", default="", help="Slack app signing secret")
    p_slack.add_argument("--signing-secret-env", default="", help="env var holding the Slack app signing secret")
    p_slack.add_argument("--bot-token", default="", help="Slack bot OAuth token (xoxb-...)")
    p_slack.add_argument("--bot-token-env", default="", help="env var holding the Slack bot OAuth token")
    p_slack.add_argument("--bot-user-id", default="", help="optional Slack bot user ID (auto-detected via auth.test)")
    p_slack.add_argument("--bot-id", default="", help="optional Slack bot ID")
    p_slack.add_argument("--channel", action="append", default=[], help="restrict bot to these Slack channel IDs (repeatable; omit for any joined channel)")
    p_slack.add_argument("--all-channels", action="store_true", help="allow mentions in any channel the bot is invited to")
    p_slack.add_argument("--disable-dm", action="store_true", help="disallow direct messages to this bot")
    p_slack.add_argument("--github-app-id", default="", help="read-only GitHub App ID for opening private GitHub links")
    p_slack.add_argument("--github-private-key-file", default="", help="path to GitHub App PEM private key (stored in owner private S3 bucket)")
    p_slack.add_argument("--github-allowed-owners", default="", help="comma-separated GitHub org/user owners allowed to use the App token")

    p_manifest = sub.add_parser("slack-manifest", help="print a Slack App Manifest JSON for an owner's bot")
    p_manifest.add_argument("--display-name", required=True, help="owner's Slack display name (e.g. Alice)")
    p_manifest.add_argument("--suffix", default=SLACK_DEFAULT_SUFFIX, help=f"display-name suffix (default: {SLACK_DEFAULT_SUFFIX})")
    p_manifest.add_argument("--owner", default="", help="optional owner slug to read slack_function_url from local state")
    p_manifest.add_argument("--request-url", default="", help="override Event Subscriptions Request URL")

    p_asks = sub.add_parser("asks", help="list questions asked of the owner's share / Slack bot (owner account S3)")
    p_asks.add_argument("--owner", default="", help="owner short slug (auto-detected if only one exists)")
    p_asks.add_argument("--profile", default="", help="AWS profile in the owner's hosting account")
    p_asks.add_argument("--limit", type=int, default=20, help="maximum records to show (default: 20)")
    p_asks.add_argument("--since", default="", help="only show asks on or after YYYY-MM-DD (UTC)")
    p_asks.add_argument("--surface", choices=["slack", "mcp"], default="", help="filter by surface")
    p_asks.add_argument("--full", action="store_true", help="show full answers and citation handles")
    p_asks.add_argument("--json", action="store_true", help="output raw JSON")

    p_trace = sub.add_parser("trace", help="reverse-trace a Slack link to its S3 ask log and resolved citations")
    clync.add_trace_args(p_trace)

    p_voice = sub.add_parser("voice", help="customize your private stance principles & human-facing voice guide")
    clync.add_voice_args(p_voice)

    p_pset = sub.add_parser("persona-set", help="upload or clear the owner's private stance/voice profile in S3")
    p_pset.add_argument("--owner", default="", help="owner short slug (auto-detected if only one exists)")
    p_pset.add_argument("--profile", default="", help="AWS profile in the owner's hosting account")
    p_pset.add_argument("--stance-file", default="", help="markdown/text file of the owner's general decision principles")
    p_pset.add_argument("--voice-file", default="", help="markdown/text file of the owner's human-facing voice guide")
    p_pset.add_argument("--clear", action="store_true", help="remove the stored persona profile")

    p_pshow = sub.add_parser("persona-show", help="print the owner's stored private stance/voice profile from S3")
    p_pshow.add_argument("--owner", default="", help="owner short slug (auto-detected if only one exists)")
    p_pshow.add_argument("--profile", default="", help="AWS profile in the owner's hosting account")

    args = parser.parse_args(argv)
    if args.cmd == "scope-test-deny" and not (args.keywords or args.meanings):
        parser.error("scope-test-deny needs at least one --keyword or --meaning")
    if args.cmd == "deploy":
        if not args.tokenizer_json:
            tok = next(
                (
                    p
                    for pat in (
                        ".cache/huggingface/hub/models--gpahal--bge-m3-onnx-int8/snapshots/*/tokenizer.json",
                        ".cache/huggingface/hub/models--BAAI--bge-m3/snapshots/*/tokenizer.json",
                    )
                    for p in Path.home().glob(pat)
                ),
                None,
            )
            if not tok:
                raise SystemExit("pass --tokenizer-json pointing to BGE-M3 tokenizer.json")
            args.tokenizer_json = str(tok)
        return cmd_deploy(args)
    if args.cmd == "deploy-data":
        return cmd_deploy_data(args)
    if args.cmd == "scope-survey":
        return cmd_scope_survey(args)
    if args.cmd == "scope-set":
        return cmd_scope_set(args)
    if args.cmd == "scope-test-deny":
        return cmd_scope_test_deny(args)
    if args.cmd == "scope-show":
        return cmd_scope_show(args)
    if args.cmd == "scope-topics":
        return cmd_scope_topics(args)
    if args.cmd == "scope-topics-set":
        return cmd_scope_topics_set(args)
    if args.cmd == "scope-leftovers":
        return cmd_scope_leftovers(args)
    if args.cmd == "scope-decide":
        return cmd_scope_decide(args)
    if args.cmd == "push":
        try:
            return cmd_push(args)
        except share_client.ShareDatabaseUnavailable as exc:
            message = f"push skipped: {exc}; the next push resumes from the last saved batch"
            print(f"WARNING: {message}", file=sys.stderr, flush=True)
            if args.scheduled:
                clync.notify(clync.NOTIFY_WARN, f"clync share push skipped ({args.owner})", message)
            return 0
    if args.cmd == "daily-push-on":
        return cmd_daily_push_on(args)
    if args.cmd == "daily-push-off":
        return cmd_daily_push_off(args)
    if args.cmd == "sync-report":
        return cmd_sync_report(args)
    if args.cmd == "deploy-slack":
        return cmd_deploy_slack(args)
    if args.cmd == "slack-manifest":
        return cmd_slack_manifest(args)
    if args.cmd == "asks":
        return cmd_asks(args)
    if args.cmd == "trace":
        return cmd_trace(args)
    if args.cmd == "voice":
        return cmd_voice(args)
    if args.cmd == "persona-set":
        return cmd_persona_set(args)
    if args.cmd == "persona-show":
        return cmd_persona_show(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

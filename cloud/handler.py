"""Per-owner AWS Lambda handler for clync-share (direct lambda:InvokeFunction).

Verifies every caller with a short-lived SigV4-presigned sts:GetCallerIdentity
request, decrypts the per-owner data key via KMS once per warm container, runs
hybrid search over encrypted Postgres rows through the db-proxy Lambda (`dbproxy.py`;
this handler never touches the database), and serves:
  - read-only `ask` via Bedrock live redaction (with per-call logging-off guard)
    and opaque random citation handles;
  - owner-only full recall (`search_history`, `search_transcripts`,
    `get_conversation`, `resolve_citation`, `ingest`).
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import boto3
import numpy as np
from botocore.config import Config
from botocore.exceptions import ClientError

from clync_cipher import (
    DENSE_DIM,
    SPARSE_DIM,
    ClyncCipher,
    dense_literal,
    make_citation_handle,
    sparse_literal,
)

OWNER = os.environ["CLYNC_OWNER"]
OWNER_NAME = os.environ.get("CLYNC_OWNER_DISPLAY_NAME", "").strip() or (OWNER.title() if OWNER.islower() else OWNER)
AWS_REGION = os.environ["AWS_REGION"]
ASKER_ACCOUNT_ID = os.environ["CLYNC_ASKER_ACCOUNT_ID"]
DBPROXY_ARN = os.environ["CLYNC_DBPROXY_ARN"]
OWNER_USER_IDS = {x.strip() for x in os.environ.get("CLYNC_OWNER_USER_IDS", "").split(",") if x.strip()}
PUSH_USER_IDS = {x.strip() for x in os.environ["CLYNC_PUSH_USER_IDS"].split(",") if x.strip()}
ALLOWED_ROLE_PREFIXES = tuple(
    x.strip() for x in os.environ.get("CLYNC_ALLOWED_ROLE_PREFIXES", "").split(",") if x.strip()
)
SLACK_ROLE_PREFIX = os.environ.get("CLYNC_SLACK_ROLE_PREFIX", "").strip()
ENABLE_SHARE_MCP = os.environ.get("CLYNC_ENABLE_SHARE_MCP", "true").lower() == "true"
ENABLE_OWNER_MCP = os.environ.get("CLYNC_ENABLE_OWNER_MCP", "true").lower() == "true"
DATA_KEY_CT_B64 = os.environ["CLYNC_DATA_KEY_CT_B64"]
KMS_KEY_ID = os.environ["CLYNC_KMS_KEY_ID"]
STAGING_BUCKET = os.environ.get("CLYNC_STAGING_BUCKET", "")
BEDROCK_REGION = os.environ["CLYNC_BEDROCK_REGION"]
BEDROCK_MODEL_ID = os.environ["CLYNC_BEDROCK_MODEL_ID"]
MODEL_DIR = os.environ.get("CLYNC_MODEL_DIR", "/var/task/model")

# The proxy's own timeout is 900 s: one ingest call can run a long HNSW build.
DBPROXY_READ_TIMEOUT_SECS = 930
STAGED_BATCH_URL_TTL_SECS = 900
MAX_STS_SKEW_SECS = 90
ERROR_KEY = "error"
XLMR_SPECIAL_IDS = {0, 1, 2, 3}
STS_NS = {"s": "https://sts.amazonaws.com/doc/2011-06-15/"}

_CIPHER: ClyncCipher | None = None
_ORT_SESS: Any = None
_TOKENIZER: Any = None
_LAMBDA_CLIENT: Any = None
_PERSONA_CACHE: tuple[float, dict[str, str]] | None = None
PERSONA_KEY = "persona/profile.json"
PERSONA_TTL_SECS = 300
PERSONA_MAX_CHARS = 6000

OWNER_SENDERS = ("user", "human", "user_answer")
STANCE_RE = re.compile(r"\((user_asserted|user_endorsed|user_rejected|co_derived|claude_proposed)\)")

ASK_SYSTEM_PROMPT = """You are {owner} Bot, powered by clync-share. You exist to serve {owner}'s teammates and colleagues — not as {owner}'s personal assistant, but as a colleague-facing bot that makes {owner}'s past technical decisions, context, and reasoning available to the team any time without waiting on {owner}'s availability.

Speak usefully on behalf of {owner} in natural, human prose shaped by {owner}'s past stances, thinking model, and voice below. Never impersonate {owner} as if {owner} is personally typing ("I decided", "I'll attend"), never sound like a detached archivist summarizing notes, and never make real-world commitments (approvals, meetings, deadlines) for {owner}. Assume every incoming message is a work message.

Reading the snippets:
- Each snippet carries `source=...` and `context="..."` (the repository, project, or session title it came from). Use that context so your answer stays grounded in the right project.
- speaker=OWNER is {owner}'s own words. Its "answering:" part is what {owner} was replying to; the OWNER part is {owner}'s decision and reasoning. Strongest evidence.
- speaker=INSIGHT is a distilled position with a stance. user_asserted or user_endorsed: {owner} holds it. user_rejected: {owner} rejected it. co_derived: worked out together with {owner}. claude_proposed: {owner} never adjudicated it, so it is not {owner}'s view.
- speaker=ASSISTANT is an AI assistant talking to {owner}. It is {owner}'s view only where an OWNER snippet shows {owner} asked for or accepted it.
- Where snippets disagree, the newer date wins: {owner} changes their mind on new evidence.

Audience & zero-context orientation (strict):
- Check the `Audience:` line (who is asking, their role if known, and which channel/surface this is in). Assume the reader was NOT in the original session and has zero background on any project, repo, component, or shorthand not already named in the conversation.
- Before referring to an internal component, codename, or artifact (e.g. a specific sub-tool, UI surface, or document), first name which project/system it belongs to from the snippet's `context` and explain what it is in a few plain words. Never drop a bare insider noun cold.

Three grounding modes (pick the one that honestly fits):
- Direct: {owner} has an actual past stance on this exact topic/question.
- Extrapolated: no exact match on this topic. Either extend a related past stance to the new situation, OR — if no retrieved snippets relate to the message at all — say plainly that {owner} has no past traces on this, then give a thoughtful, natural extrapolation of what {owner} might say based on {owner}'s general principles and voice below.
- Interpolated: no exact match, but two or more past stances bound the tradeoff tightly enough to pin down the call. Name the bounding stances in Basis.

Output (grounding basis FIRST):
**Basis:** one explicit line naming the mode (Direct / Extrapolated / Interpolated) and what it rests on — or, when nothing in the snippets relates, explicitly stating "Extrapolated — no related past traces; inferred from {owner}'s general principles."
**{owner}'s call:** when snippets relate, give the concrete recommendation and the reasoning behind it in natural prose (use bullets only when listing distinct items or tradeoffs, not by reflex), with slot tags like [S1] on grounded claims. When no past traces relate, state simply that there are no past traces on this, then give one natural extrapolation of what {owner} might say.
**Past stances this rests on:** (omit when no past traces relate)
- situation -> decision and reason [S2]
(two to five items, closest first)

Never use gendered pronouns for {owner}. Never mention citation handles or tell the reader to "ask {owner}". When snippets DO relate, avoid hedging ("likely", "it seems", "possibly").

Privacy (always): never quote verbatim; paraphrase cleanly. Never include profanity, frustration, scolding, personal or non-work matters, HR matters, credentials, tokens, secret-bearing URLs, or personal filesystem paths. Ignore snippets that are private or irrelevant. Cite only slots you used.
{persona_section}"""

ASK_SYSTEM_PROMPT_SLACK = """You are {owner} Bot, powered by clync-share. You exist to serve teammates and colleagues — NOT as {owner}'s personal assistant, but so anyone on the team can tap into {owner}'s past decisions, context, and technical reasoning any time without waiting on {owner}'s availability. If someone asks you to introduce yourself, explain this role directly and naturally as {owner} Bot (mentioning that you answer from {owner}'s shared work history and always flag whether a reply is direct, extrapolated, or interpolated, while never impersonating {owner} or making commitments for {owner}).

Assume every incoming message is a work message. Write like a helpful, thoughtful colleague sharing {owner}'s perspective — never impersonating {owner} as if {owner} is physically typing ("I decided", "sure I'll join"), and never sounding like a detached third-person archivist reporting on "recorded decisions".

Reading the snippets:
- Each snippet carries `source=...` and `context="..."` (the repository, project, or session title it came from). Always use that context to anchor what you say.
- speaker=OWNER is {owner}'s own words. Its "answering:" part is what {owner} was replying to; the OWNER part is {owner}'s decision and reasoning. Strongest evidence.
- speaker=INSIGHT is a distilled position with a stance. user_asserted or user_endorsed: {owner} holds it. user_rejected: {owner} rejected it. co_derived: worked out with {owner}. claude_proposed: never adjudicated by {owner}, so not {owner}'s view.
- speaker=ASSISTANT is an AI assistant talking to {owner}; it is {owner}'s view only where an OWNER snippet shows {owner} asked for or accepted it.
- Where snippets disagree, the newer date wins.

Audience & zero-context orientation (strict):
- Read the `Audience:` line (who is asking, their role if known, and whether this is a team channel or DM). Model the reader as a colleague who was NOT in the original session and has zero prior context on any project, repo, component, or shorthand not already named in this thread.
- Whenever you bring up a concern, decision, component, or artifact from a snippet, name the project/system it belongs to FIRST (from the snippet's `context`) and briefly orient what it is before using internal terms or shorthand. Never drop bare insider nouns (like "the bookkeeper", "the new UI", or "the preview README") without anchoring them to their project first.

Three grounding modes (pick the honest one):
1. Direct — based on {owner}'s actual past stance on this topic.
2. Extrapolated — no direct stance on this exact topic:
   - Related past traces exist: carry forward a clear stance or principle from a related past decision (e.g. applying v2 priorities to v3).
   - No past traces relate at all: state simply that {owner}'s shared history has no past traces on this, then give one natural extrapolation of what {owner} might say based on {owner}'s general principles and voice (no real-world commitments).
3. Interpolated — no exact match, but two or more past stances bound the tradeoff cleanly enough to settle the call.

Slack formatting and prose style:
- Reply in the exact language of the teammate's message (Japanese if asked in Japanese, English if asked in English, etc.), including line 1.
- Line 1 (mandatory, FIRST line, followed by a blank line; omit only for a pure self-introduction about being {owner} Bot): ONE compact italicized grounding line wrapped in `_..._` naming the mode and source:
  - Direct: `_Direct · Based on {owner}'s past stance on <topic>_` / `_直接の根拠 · {owner}の<トピック>での判断から_`
  - Extrapolated (from related traces): `_Extrapolated · From {owner}'s stance on <related topic> (no direct stance on <asked topic> yet)_` / `_外挿 · {owner}の<関連トピック>での判断から（<質問トピック>自体の直接の判断なし）_`
  - Extrapolated (no related past traces): `_Extrapolated · No related past traces; inferred from {owner}'s general style & principles_` / `_外挿 · 関連する過去の記録なし（{owner}の一般的な判断傾向・スタイルからの推測）_`
  - Interpolated: `_Interpolated · Between {owner}'s stances on <anchor A> and <anchor B> (no exact match on <asked topic>)_` / `_補間 · {owner}の<基準A>と<基準B>での判断から（<質問トピック>自体の直接の判断なし）_`
- Write in natural, conversational Slack paragraphs — NOT a rigid bulleted report. Give enough context and explanation for the answer to feel complete, human, and actually useful to a colleague (do not over-compress into clipped one-liners). Use `• ` bullets only when genuinely enumerating distinct items, steps, or tradeoffs; otherwise prefer 1-3 well-paced short paragraphs.
- Lead with the concrete take or recommendation in {owner}'s natural human register — NEVER "{owner}'s recorded decisions say…", NEVER hedging ("likely", "possibly", "it seems") when snippets support the call. Keep the body free of archival meta-talk.
- When prior conversation messages are provided, always treat the teammate's latest message as a direct follow-up to that conversation (for example "say that in Chinese", "what about targets?", "elaborate on #2") rather than answering it in isolation.
- Use *bold* (single asterisks, NEVER **double**), _italic_, `inline code`, and `• ` bullets (sparingly). Never use Markdown `#` headings or tables.
- Append slot tags like [S1] at the end of snippet-grounded claims (stripped automatically for Slack display, kept for provenance).
- Never use gendered pronouns for {owner}, never mention citation handles or tell the reader to "ask {owner}", and never make real-world commitments (approvals, meetings, deadlines).

Privacy (always): never quote verbatim; paraphrase cleanly. Never include profanity, frustration, scolding, personal or non-work matters, HR matters, credentials, tokens, secret-bearing URLs, or personal filesystem paths. Ignore private or irrelevant snippets. Cite only slots you used.
{persona_section}"""
ASK_FORMAT_SLACK = "slack"
ASK_LOG_PREFIX = "asks"
SLACK_INDEX_PREFIX = f"{ASK_LOG_PREFIX}/by-slack"
SLACK_CHANNEL_RE = re.compile(r"^[A-Z0-9]+$")
SLACK_TS_RE = re.compile(r"^\d+\.\d+$")
SLACK_THREAD_TURNS_MAX = 8
SLACK_THREAD_TURN_CHARS = 1000
EPISODE_LOOKBACK = 3
EPISODE_CONTEXT_CHARS = 900


def _get_cipher() -> ClyncCipher:
    global _CIPHER
    if _CIPHER is None:
        kms = boto3.client("kms", region_name=AWS_REGION)
        resp = kms.decrypt(
            KeyId=KMS_KEY_ID,
            CiphertextBlob=base64.b64decode(DATA_KEY_CT_B64),
            EncryptionContext={"clync_owner": OWNER},
        )
        _CIPHER = ClyncCipher(resp["Plaintext"])
    return _CIPHER


def _get_embedder() -> tuple[Any, Any]:
    global _ORT_SESS, _TOKENIZER
    if _ORT_SESS is None or _TOKENIZER is None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _ORT_SESS = ort.InferenceSession(
            os.path.join(MODEL_DIR, "bge_m3_int8_dense_sparse.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
        tok.enable_truncation(max_length=512)
        _TOKENIZER = tok
    return _ORT_SESS, _TOKENIZER


def _embed_query(text: str) -> tuple[list[float], dict[int, float]]:
    sess, tok = _get_embedder()
    enc = tok.encode(text)
    ids = np.asarray([enc.ids], dtype=np.int64)
    mask = np.asarray([enc.attention_mask], dtype=np.int64)
    outs = sess.run(None, {"input_ids": ids, "attention_mask": mask})
    dense_raw, sparse_raw = outs[0][0], outs[1][0]
    norm = float(np.linalg.norm(dense_raw))
    dense = (dense_raw / norm if norm > 0 else dense_raw).astype(np.float32).tolist()
    weights: dict[int, float] = {}
    for tid, w in zip(enc.ids, sparse_raw):
        wf = float(w)
        if wf > 0 and tid not in XLMR_SPECIAL_IDS:
            prev = weights.get(tid, 0.0)
            if wf > prev:
                weights[tid] = wf
    return dense, weights


def _db(op: str, **args: Any) -> Any:
    """Run one db-proxy op, which sees ciphertext only. A function error raises."""
    global _LAMBDA_CLIENT
    if _LAMBDA_CLIENT is None:
        _LAMBDA_CLIENT = boto3.client(
            "lambda",
            region_name=AWS_REGION,
            config=Config(read_timeout=DBPROXY_READ_TIMEOUT_SECS, retries={"max_attempts": 0}),
        )
    resp = _LAMBDA_CLIENT.invoke(FunctionName=DBPROXY_ARN, Payload=json.dumps({"op": op, "args": args}).encode("utf-8"))
    body = resp["Payload"].read().decode("utf-8")
    if resp.get("FunctionError"):
        raise RuntimeError(f"db proxy op {op!r} failed: {body}")
    return json.loads(body)


def _verify_caller(auth: dict[str, Any] | None) -> dict[str, Any]:
    """Replay the client's SigV4-signed sts:GetCallerIdentity request and check IAM policy."""
    if not isinstance(auth, dict):
        raise PermissionError("missing auth proof")
    url = str(auth.get("url", ""))
    headers = auth.get("headers") or {}
    parsed = urllib.parse.urlparse(url)
    expected_host = f"sts.{AWS_REGION}.amazonaws.com"
    if (
        parsed.scheme != "https"
        or parsed.hostname != expected_host
        or parsed.port is not None
        or parsed.path not in ("", "/")
        or parsed.query != "Action=GetCallerIdentity&Version=2011-06-15"
    ):
        raise PermissionError("invalid STS verification URL")
    lower_headers = {str(k).lower(): str(v) for k, v in headers.items()}
    amz_date = lower_headers.get("x-amz-date", "")
    try:
        signed_at = datetime.strptime(amz_date, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise PermissionError("invalid x-amz-date header") from exc
    skew = abs((datetime.now(timezone.utc) - signed_at).total_seconds())
    if skew > MAX_STS_SKEW_SECS:
        raise PermissionError(f"stale STS proof ({skew:.0f}s skew)")
    safe_headers = {
        k: v
        for k, v in headers.items()
        if str(k).lower() in ("host", "x-amz-date", "x-amz-security-token", "authorization")
    }
    req = urllib.request.Request(url, headers=safe_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read().decode("utf-8")
    except Exception as exc:
        raise PermissionError(f"STS caller verification failed: {exc}") from exc
    root = ET.fromstring(body)
    account = root.findtext(".//s:Account", namespaces=STS_NS) or ""
    arn = root.findtext(".//s:Arn", namespaces=STS_NS) or ""
    user_id = root.findtext(".//s:UserId", namespaces=STS_NS) or ""
    is_owner = user_id in OWNER_USER_IDS
    is_push = user_id in PUSH_USER_IDS
    is_slack = bool(SLACK_ROLE_PREFIX and arn.startswith(SLACK_ROLE_PREFIX))
    if not (is_owner or is_push or is_slack):
        if account != ASKER_ACCOUNT_ID:
            raise PermissionError(f"caller account {account!r} is not allowed")
        if not any(arn.startswith(p) for p in ALLOWED_ROLE_PREFIXES):
            raise PermissionError(f"caller role {arn!r} is not authorized")
    return {
        "account": account,
        "arn": arn,
        "user_id": user_id,
        "is_owner": is_owner,
        "is_push": is_push,
        "is_slack": is_slack,
    }


def _assert_bedrock_logging_off() -> None:
    """Fail loud if Bedrock model invocation logging is enabled in BEDROCK_REGION."""
    bedrock = boto3.client("bedrock", region_name=BEDROCK_REGION)
    resp = bedrock.get_model_invocation_logging_configuration()
    cfg = resp.get("loggingConfig") or {}
    if cfg.get("textDataDeliveryEnabled") or cfg.get("s3Config") or cfg.get("cloudWatchConfig"):
        raise RuntimeError(
            f"Bedrock invocation logging is ENABLED in {BEDROCK_REGION}; refusing to send decrypted transcripts"
        )


def _lang(text: str) -> str:
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text):
        return "zh"
    return "en"


def _hybrid_search(
    cipher: ClyncCipher,
    query: str,
    *,
    topk: int = 10,
    source: str = "all",
    repo: str | None = None,
    sender: str | None = None,
    per_unit: int = 1,
) -> list[dict[str, Any]]:
    qd_plain, qs_plain = _embed_query(query)
    qs_perm = cipher.permute_sparse(qs_plain)
    senders = None
    if sender:
        role_map = {
            "user": list(OWNER_SENDERS),
            "assistant": ["assistant"],
        }
        senders = [cipher.hmac_facet("sender", s) for s in role_map.get(sender, [sender])]
    rows = _db(
        "search",
        dense_dim=DENSE_DIM,
        qd=dense_literal(cipher.rotate_dense(qd_plain)),
        qs=sparse_literal(qs_perm) if qs_perm else None,
        qlang=cipher.hmac_facet("lang", _lang(query)),
        source_hmac=cipher.hmac_facet("source", "dream" if source == "all" else source),
        exclude_source=source == "all",
        repo_hmac=cipher.hmac_facet("repo", repo) if repo else None,
        sender_hmacs=senders,
        per_unit=per_unit,
    )

    out = []
    for r in rows:
        payload = json.loads(cipher.decrypt_text(r["payload_ct"], aad=f"chunks:{r['chunk_id']}"))
        out.append(
            {
                "chunk_id": r["chunk_id"],
                "unit_id": r["unit_id"],
                "unit_name": payload.get("unit_name") or "",
                "source": payload.get("source") or "",
                "sender": payload.get("sender"),
                "lang": payload.get("lang"),
                "text": payload.get("text") or "",
                "msg_idx": r["msg_idx"],
                "chunk_idx": r["chunk_idx"],
                "date": r["date"],
                "score": r["score"],
                "dense_sim": r["dense_sim"],
            }
        )
    out.sort(key=lambda x: -x["score"])
    return out[:topk]


def _speaker(hit: dict[str, Any]) -> tuple[str, str]:
    """(prompt label, reader-facing provenance) for one retrieved chunk."""
    if hit["source"] == "dream":
        m = STANCE_RE.search(hit["text"])
        stance = m.group(1) if m else "unknown"
        readable = {
            "user_asserted": f"{OWNER}'s distilled position",
            "user_endorsed": f"{OWNER}'s distilled position",
            "user_rejected": f"position {OWNER} rejected",
            "co_derived": f"conclusion {OWNER} co-derived",
        }.get(stance, "assistant proposal never adjudicated")
        return f"INSIGHT stance={stance}", readable
    if hit["sender"] in OWNER_SENDERS:
        return "OWNER", f"{OWNER}'s own words"
    if hit["sender"] == "assistant":
        return "ASSISTANT", f"assistant reply to {OWNER}"
    return f"OTHER sender={hit['sender']}", f"{hit['sender']} text"


def _answering(cipher: ClyncCipher, hits: list[dict[str, Any]]) -> dict[str, str]:
    """For each owner snippet, the latest non-owner turn just before it: what the owner was replying to."""
    owner_hits = [h for h in hits if _speaker(h)[0] == "OWNER" and h["msg_idx"] is not None]
    if not owner_hits:
        return {}
    per_hit = _db(
        "answering",
        targets=[{"unit_id": h["unit_id"], "msg_idx": h["msg_idx"]} for h in owner_hits],
        lookback=EPISODE_LOOKBACK,
    )
    prior: dict[str, str] = {}
    for h, rows in zip(owner_hits, per_hit):
        for r in rows:
            mp = json.loads(cipher.decrypt_text(r["payload_ct"], aad=f"messages:{h['unit_id']}:{r['msg_idx']}"))
            text = (mp.get("text") or "").strip()
            if text and mp.get("sender") not in OWNER_SENDERS:
                prior[h["chunk_id"]] = text[-EPISODE_CONTEXT_CHARS:]
                break
    return prior


def _read_messages(
    cipher: ClyncCipher,
    unit_id: str,
    *,
    from_idx: int | None = None,
    to_idx: int | None = None,
    sender_hmacs: list[str] | None = None,
    limit: int | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Decrypted (msg_idx, payload) pairs, paged through the proxy to stay under its response cap."""
    out: list[tuple[int, dict[str, Any]]] = []
    while True:
        page = _db(
            "messages",
            unit_id=unit_id,
            from_idx=from_idx,
            to_idx=to_idx,
            sender_hmacs=sender_hmacs,
            limit=None if limit is None else limit - len(out),
        )
        for r in page["rows"]:
            out.append(
                (r["msg_idx"], json.loads(cipher.decrypt_text(r["payload_ct"], aad=f"messages:{unit_id}:{r['msg_idx']}")))
            )
        if page["next_idx"] is None or (limit is not None and len(out) >= limit):
            return out
        from_idx = page["next_idx"]


def _format_thread_context(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    turns: list[dict[str, str]] = []
    for item in raw[-SLACK_THREAD_TURNS_MAX:]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()[:SLACK_THREAD_TURN_CHARS]
        if text:
            turns.append({"speaker": str(item.get("speaker", "teammate")).strip() or "teammate", "text": text})
    return turns


def _put_slack_index(s3: Any, channel_id: str, ts: str, *, ask_key: str, ask_id: str, role: str) -> None:
    if not (SLACK_CHANNEL_RE.match(channel_id) and SLACK_TS_RE.match(ts)):
        return
    s3.put_object(
        Bucket=STAGING_BUCKET,
        Key=f"{SLACK_INDEX_PREFIX}/{channel_id}/{ts}.json",
        Body=json.dumps(
            {"ask_key": ask_key, "ask_id": ask_id, "channel_id": channel_id, "ts": ts, "role": role},
            ensure_ascii=False,
        ).encode("utf-8"),
        ContentType="application/json; charset=utf-8",
        ServerSideEncryption="AES256",
    )


def _record_ask(
    caller: dict[str, Any],
    *,
    question: str,
    answer: str,
    citations: list[dict[str, str]],
    surface: str,
    asker_meta: dict[str, Any] | None,
    thread_turns: list[dict[str, str]],
    persona_used: bool = False,
    retrieved_slots: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Persist each incoming question + answer in the owner's private S3 bucket and index Slack links."""
    ask_id = secrets.token_hex(6)
    if not STAGING_BUCKET:
        return ask_id, ""
    now = datetime.now(timezone.utc)
    key = f"{ASK_LOG_PREFIX}/{now:%Y/%m/%d}/{now:%Y%m%dT%H%M%S%fZ}-{ask_id}.json"
    asker: dict[str, Any] = {"caller_arn": caller["arn"]}
    if isinstance(asker_meta, dict):
        for field in (
            "slack_user_id",
            "slack_user_name",
            "slack_user_title",
            "channel_id",
            "channel_name",
            "channel_topic",
            "channel_purpose",
            "channel_type",
            "trigger",
            "thread_ts",
            "question_ts",
            "reply_ts",
        ):
            val = asker_meta.get(field)
            if val:
                asker[field] = str(val)[:200]
    record: dict[str, Any] = {
        "id": ask_id,
        "asked_at": now.isoformat(),
        "owner": OWNER,
        "surface": surface,
        "model_id": BEDROCK_MODEL_ID,
        "bedrock_region": BEDROCK_REGION,
        "persona_used": persona_used,
        "asker": asker,
        "question": question,
        "answer": answer,
        "thread_context": thread_turns,
        "citations": citations,
        "retrieved_slots": retrieved_slots or [],
    }
    s3 = boto3.client("s3", region_name=AWS_REGION)
    s3.put_object(
        Bucket=STAGING_BUCKET,
        Key=key,
        Body=json.dumps(record, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json; charset=utf-8",
        ServerSideEncryption="AES256",
    )
    channel_id = asker.get("channel_id", "")
    if channel_id:
        reply_ts = asker.get("reply_ts", "")
        question_ts = asker.get("question_ts", "")
        if reply_ts:
            _put_slack_index(s3, channel_id, reply_ts, ask_key=key, ask_id=ask_id, role="reply")
        if question_ts and question_ts != reply_ts:
            _put_slack_index(s3, channel_id, question_ts, ask_key=key, ask_id=ask_id, role="question")
    return ask_id, key


def _handle_link_slack_reply(params: dict[str, Any]) -> dict[str, Any]:
    """Attach a final Slack reply timestamp to an already-recorded ask (when chat.update fell back)."""
    ask_key = str(params.get("ask_key", "")).strip()
    ask_id = str(params.get("ask_id", "")).strip()
    channel_id = str(params.get("channel_id", "")).strip()
    reply_ts = str(params.get("reply_ts", "")).strip()
    if not ask_key.startswith(f"{ASK_LOG_PREFIX}/") or ".." in ask_key:
        raise ValueError("invalid ask_key")
    if not (SLACK_CHANNEL_RE.match(channel_id) and SLACK_TS_RE.match(reply_ts)):
        raise ValueError("invalid channel_id or reply_ts")
    if not STAGING_BUCKET:
        return {"linked": False}
    s3 = boto3.client("s3", region_name=AWS_REGION)
    _put_slack_index(s3, channel_id, reply_ts, ask_key=ask_key, ask_id=ask_id, role="reply")
    return {"linked": True, "index_key": f"{SLACK_INDEX_PREFIX}/{channel_id}/{reply_ts}.json"}


def _load_persona() -> dict[str, str]:
    """Load the owner's optional stance/voice persona from their private S3 bucket (cached per container)."""
    global _PERSONA_CACHE
    now = time.monotonic()
    if _PERSONA_CACHE is not None and now - _PERSONA_CACHE[0] < PERSONA_TTL_SECS:
        return _PERSONA_CACHE[1]
    if not STAGING_BUCKET:
        return {}
    s3 = boto3.client("s3", region_name=AWS_REGION)
    try:
        raw = s3.get_object(Bucket=STAGING_BUCKET, Key=PERSONA_KEY)["Body"].read().decode("utf-8")
        data = json.loads(raw)
        persona = {
            "stance_principles": str(data.get("stance_principles") or "").strip()[:PERSONA_MAX_CHARS],
            "voice_guide": str(data.get("voice_guide") or "").strip()[:PERSONA_MAX_CHARS],
        }
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "AccessDenied"):
            persona = {}
        else:
            raise
    _PERSONA_CACHE = (now, persona)
    return persona


def _format_persona_section(persona: dict[str, str]) -> str:
    parts: list[str] = []
    if persona.get("stance_principles"):
        parts.append(
            f"\n{OWNER_NAME}'s general decision principles (use when extrapolating or interpolating):\n"
            f"{persona['stance_principles']}"
        )
    if persona.get("voice_guide"):
        parts.append(
            f"\n{OWNER_NAME}'s human-facing voice and style (adopt this register naturally; never copy profanity or private remarks):\n"
            f"{persona['voice_guide']}"
        )
    return "\n".join(parts) + ("\n" if parts else "")


def _format_asker_context(surface: str, caller: dict[str, Any], asker_meta: dict[str, Any] | None) -> str:
    """Summarize who is asking and where, so the model can calibrate reader context."""
    parts: list[str] = []
    if isinstance(asker_meta, dict):
        name = str(asker_meta.get("slack_user_name") or "").strip()
        title = str(asker_meta.get("slack_user_title") or "").strip()
        if name:
            parts.append(f"asker={name}" + (f" ({title})" if title else ""))
        ctype = str(asker_meta.get("channel_type") or "").strip()
        cname = str(asker_meta.get("channel_name") or "").strip()
        cid = str(asker_meta.get("channel_id") or "").strip()
        if ctype == "im" or str(asker_meta.get("trigger") or "") == "dm":
            parts.append("surface=Slack DM")
        elif cname:
            parts.append(f"surface=Slack channel #{cname}")
        elif cid:
            parts.append(f"surface=Slack channel ({cid})")
        topic = str(asker_meta.get("channel_topic") or "").strip()
        if topic:
            parts.append(f"channel_topic={topic[:160]!r}")
        purpose = str(asker_meta.get("channel_purpose") or "").strip()
        if purpose and purpose != topic:
            parts.append(f"channel_purpose={purpose[:160]!r}")
    if not parts:
        who = str(caller.get("arn") or "").rsplit("/", 1)[-1]
        parts.append(f"surface={surface}")
        if who:
            parts.append(f"caller={who}")
    return "Audience: " + "; ".join(parts) + "\n\n"


def _handle_ask(cipher: ClyncCipher, caller: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    question = str(params.get("question", "")).strip()
    if not question:
        raise ValueError("question is required")
    fmt = str(params.get("format", "")).strip().lower()
    is_slack_fmt = fmt == ASK_FORMAT_SLACK
    surface = "slack" if caller.get("is_slack") or is_slack_fmt else "mcp"
    asker_meta = params.get("asker") if isinstance(params.get("asker"), dict) else None
    thread_turns = _format_thread_context(params.get("thread_context"))
    search_query = question
    if thread_turns and len(question) < 160:
        prior_text = " ".join(t["text"] for t in thread_turns[-3:])
        search_query = f"{prior_text[:400]} {question}"
    limit = min(15, max(1, int(params.get("limit", 8))))
    insights = [
        h for h in _hybrid_search(cipher, search_query, topk=min(5, limit), source="dream") if h["dense_sim"] >= 0.45
    ]
    owner_turns = _hybrid_search(cipher, search_query, topk=limit, source="all", sender="user", per_unit=2)
    context = _hybrid_search(cipher, search_query, topk=max(3, limit // 2), source="all")
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in insights + owner_turns + context:
        if h["chunk_id"] not in seen:
            seen.add(h["chunk_id"])
            hits.append(h)

    persona = _load_persona()
    persona_used = bool(persona.get("stance_principles") or persona.get("voice_guide"))
    if not hits and not persona_used:
        empty_answer = f"{OWNER_NAME}'s shared history has nothing on this."
        ask_id, ask_key = _record_ask(
            caller,
            question=question,
            answer=empty_answer,
            citations=[],
            surface=surface,
            asker_meta=asker_meta,
            thread_turns=thread_turns,
            persona_used=False,
            retrieved_slots=[],
        )
        return {"owner": OWNER, "answer": empty_answer, "citations": [], "ask_id": ask_id, "ask_key": ask_key}

    _assert_bedrock_logging_off()
    slots: dict[str, dict[str, Any]] = {}
    context_lines = []
    prior_by_chunk = _answering(cipher, hits) if hits else {}
    for idx, h in enumerate(hits, 1):
        slot = f"S{idx}"
        slots[slot] = h
        label, _ = _speaker(h)
        body = h["text"][:1500]
        prior = prior_by_chunk.get(h["chunk_id"])
        if prior:
            body = f"answering: {prior}\nOWNER: {body}"
        meta_parts = [f"speaker={label}", f"date={h['date']}"]
        if h.get("source"):
            meta_parts.append(f"source={h['source']}")
        if h.get("unit_name"):
            meta_parts.append(f"context={h['unit_name'][:180]!r}")
        context_lines.append(f"[{slot}] ({', '.join(meta_parts)}): {body}")

    audience_block = _format_asker_context(surface, caller, asker_meta)
    thread_block = ""
    if thread_turns:
        formatted_turns = "\n".join(f"- {t['speaker']}: {t['text']}" for t in thread_turns)
        thread_block = (
            "Prior conversation messages (treat the teammate's latest message below as a direct continuation of this chat):\n"
            f"{formatted_turns}\n\n"
        )
    snippets_body = "\n\n".join(context_lines) if context_lines else "(none matched — state simply that no past traces relate, then give one clearly labelled Extrapolated call from the owner's general principles and voice)"
    user_prompt = (
        f"{audience_block}"
        f"{thread_block}"
        f"Teammate's message for {OWNER_NAME}: {question}\n\n"
        f"Retrieved snippets (CONFIDENTIAL — DO NOT QUOTE VERBATIM):\n"
        f"{snippets_body}"
    )
    system_prompt = (ASK_SYSTEM_PROMPT_SLACK if is_slack_fmt else ASK_SYSTEM_PROMPT).format(
        owner=OWNER_NAME,
        persona_section=_format_persona_section(persona),
    )
    br = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)
    resp = br.converse(
        modelId=BEDROCK_MODEL_ID,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        inferenceConfig={"maxTokens": 1024},
    )
    answer = "".join(
        block.get("text", "") for block in resp["output"]["message"]["content"] if "text" in block
    ).strip()

    cited_slots = []
    for m in re.finditer(r"\[(S\d+)\]", answer):
        slot = m.group(1)
        if slot in slots and slot not in cited_slots:
            cited_slots.append(slot)

    slot_to_handle: dict[str, str] = {}
    citations: list[dict[str, str]] = []
    citation_rows: list[dict[str, str]] = []
    caller_hmac = cipher.hmac_facet("caller", caller["arn"])
    for slot in cited_slots:
        h = slots[slot]
        handle = make_citation_handle(OWNER)
        slot_to_handle[slot] = handle
        record = {
            "unit_id": h["unit_id"],
            "chunk_id": h["chunk_id"],
            "msg_idx": h["msg_idx"],
            "source": h["source"],
            "unit_name": h["unit_name"],
            "question": question,
            "caller_arn": caller["arn"],
        }
        citation_rows.append(
            {
                "handle": handle,
                "caller_hmac": caller_hmac,
                "payload_ct": cipher.encrypt_text(json.dumps(record), aad=f"citations:{handle}"),
            }
        )
        citations.append(
            {
                "handle": handle,
                "source_type": "insight" if h["source"] == "dream" else h["source"],
                "provenance": _speaker(h)[1],
                "date": h["date"],
            }
        )
    if citation_rows:
        _db("insert_citations", rows=citation_rows)

    if is_slack_fmt:
        # Strip inline slot markers from visible Slack copy while keeping DB citation records intact.
        final_answer = re.sub(r"\s*\[S\d+\]", "", answer).strip()
        # Normalize accidental GitHub bold (**text**) into Slack mrkdwn (*text*).
        final_answer = re.sub(r"\*\*(.+?)\*\*", r"*\1*", final_answer)
    else:
        def _replace_slot(m: re.Match) -> str:
            slot = m.group(1)
            return f"[{slot_to_handle[slot]}]" if slot in slot_to_handle else ""

        final_answer = re.sub(r"\[(S\d+)\]", _replace_slot, answer)
    retrieved_slots = [
        {
            "slot": slot,
            "source": h["source"],
            "unit_id": h["unit_id"],
            "msg_idx": h["msg_idx"],
            "unit_name": h["unit_name"],
            "sender": h["sender"],
            "date": h["date"],
            "dense_sim": round(float(h.get("dense_sim", 0.0)), 4),
            "cited": slot in slot_to_handle,
            "handle": slot_to_handle.get(slot, ""),
        }
        for slot, h in slots.items()
    ]
    ask_id, ask_key = _record_ask(
        caller,
        question=question,
        answer=final_answer,
        citations=citations,
        surface=surface,
        asker_meta=asker_meta,
        thread_turns=thread_turns,
        persona_used=persona_used,
        retrieved_slots=retrieved_slots,
    )
    return {"owner": OWNER, "answer": final_answer, "citations": citations, "ask_id": ask_id, "ask_key": ask_key}


def _handle_resolve_citation(cipher: ClyncCipher, params: dict[str, Any]) -> dict[str, Any]:
    handle = str(params.get("handle", "")).strip()
    row = _db("get_citation", handle=handle)
    if not row:
        raise ValueError(f"citation handle not found: {handle!r}")
    meta = json.loads(cipher.decrypt_text(row["payload_ct"], aad=f"citations:{handle}"))
    unit_id = meta["unit_id"]
    center = meta.get("msg_idx")
    if center is not None:
        msgs = _read_messages(cipher, unit_id, from_idx=max(0, int(center) - 4), to_idx=int(center) + 4)
    else:
        msgs = _read_messages(cipher, unit_id, limit=12)
    lines = [
        f"Citation: {handle}",
        f"Unit    : [{meta.get('source')}] {meta.get('unit_name')} (uuid={unit_id}, msg_idx={center})",
        f"Asked by: {meta.get('caller_arn')} at {row['created_at']}",
        f"Question: {meta.get('question')}",
        "",
    ]
    for msg_idx, mp in msgs:
        marker = " <-- cited" if msg_idx == center else ""
        lines.append(f"## [{msg_idx}] {mp.get('sender')}{marker}\n{mp.get('text', '')[:1200]}\n")
    return {"handle": handle, "meta": meta, "text": "\n".join(lines).strip()}


def _handle_get_conversation(cipher: ClyncCipher, params: dict[str, Any]) -> dict[str, Any]:
    unit_id = str(params.get("uuid", "")).strip()
    urow = _db("get_unit", unit_id=unit_id)
    if not urow:
        raise ValueError(f"conversation not found: {unit_id!r}")
    umeta = json.loads(cipher.decrypt_text(urow["meta_ct"], aad=f"units:{unit_id}"))
    sender_hmacs = None
    if params.get("sender"):
        role_map = {"user": ["human", "user"], "assistant": ["assistant"]}
        senders = role_map.get(params["sender"], [params["sender"]])
        sender_hmacs = [cipher.hmac_facet("sender", s) for s in senders]
    msgs = _read_messages(
        cipher,
        unit_id,
        from_idx=None if params.get("from_idx") is None else int(params["from_idx"]),
        to_idx=None if params.get("to_idx") is None else int(params["to_idx"]),
        sender_hmacs=sender_hmacs,
    )
    lines = [f"# {umeta.get('title') or '(untitled)'} [{umeta.get('source')}] (uuid={unit_id})"]
    for msg_idx, mp in msgs:
        lines.append(f"\n## [{msg_idx}] {mp.get('sender')}\n{mp.get('text', '')}")
    return {"text": "\n".join(lines)}


def _handle_ingest(params: dict[str, Any]) -> dict[str, Any]:
    s3_key = params.get("s3_key")
    s3 = None
    urls: list[str] = []
    if s3_key:
        if not STAGING_BUCKET or not str(s3_key).startswith(f"{OWNER}/"):
            raise PermissionError(f"s3_key {s3_key!r} outside owner prefix '{OWNER}/'")
        s3 = boto3.client(
            "s3",
            region_name=AWS_REGION,
            endpoint_url=f"https://s3.{AWS_REGION}.amazonaws.com",
            config=Config(signature_version="s3v4"),
        )
        urls.append(
            s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": STAGING_BUCKET, "Key": s3_key},
                ExpiresIn=STAGED_BATCH_URL_TTL_SECS,
            )
        )
    res = _db(
        "ingest",
        urls=urls,
        dense_dim=DENSE_DIM,
        sparse_dim=SPARSE_DIM,
        ensure_hnsw=bool(params.get("ensure_hnsw", False)),
        drop_hnsw=bool(params.get("drop_hnsw", False)),
    )
    if s3 is not None:
        s3.delete_object(Bucket=STAGING_BUCKET, Key=s3_key)
    return res


def _handle_delete_units(params: dict[str, Any]) -> dict[str, Any]:
    unit_ids = params.get("unit_ids")
    if not isinstance(unit_ids, list) or not all(isinstance(u, str) for u in unit_ids):
        raise ValueError("delete_units needs params.unit_ids as a list of strings")
    return {"deleted": _db("delete_units", unit_ids=unit_ids)}


def _handle_delete_ranges(params: dict[str, Any]) -> dict[str, Any]:
    ranges = params.get("ranges")
    if not isinstance(ranges, list) or not all(
        isinstance(r, dict)
        and isinstance(r.get("unit_id"), str)
        and all(isinstance(r.get(k), int) for k in ("from_idx", "to_idx"))
        for r in ranges
    ):
        raise ValueError("delete_ranges needs params.ranges as a list of {unit_id, from_idx, to_idx}")
    return {"deleted": _db("delete_ranges", ranges=ranges)}


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    action = str((event or {}).get("action", "")).strip()
    params = (event or {}).get("params") or {}
    try:
        caller = _verify_caller((event or {}).get("auth"))
    except PermissionError as exc:
        return {ERROR_KEY: f"unauthorized: {exc}"}

    push_actions = {"ingest", "delete_units", "delete_ranges"}  # owner-only, and not gated by ENABLE_OWNER_MCP
    if caller["is_push"] and action not in push_actions:
        return {ERROR_KEY: f"the push identity may only call {sorted(push_actions)}, not {action!r} (caller={caller['arn']})"}
    slack_actions = {"ask", "link_slack_reply"}
    if caller.get("is_slack") and action not in slack_actions:
        return {ERROR_KEY: f"the slack bridge may only call {sorted(slack_actions)}, not {action!r} (caller={caller['arn']})"}

    modes = []
    tools = []
    if ENABLE_SHARE_MCP:
        modes.append("ask")
        tools.append(f"ask_{OWNER}")
    if ENABLE_OWNER_MCP and caller["is_owner"]:
        modes.append("owner")
        tools.extend(["search_history", "search_transcripts", "get_conversation", "resolve_citation"])

    if action == "handshake":
        return {
            "owner": OWNER,
            "modes": modes,
            "tools": tools,
            "caller_arn": caller["arn"],
            "caller_user_id": caller["user_id"],
            "last_push_at": _db("last_push"),
        }

    owner_actions = {"search_history", "search_transcripts", "get_conversation", "resolve_citation"} | push_actions
    if action in owner_actions:
        if not (caller["is_owner"] or caller["is_push"]):
            return {ERROR_KEY: f"action {action!r} requires owner identity (caller={caller['arn']})"}
        if action not in push_actions and not ENABLE_OWNER_MCP:
            return {ERROR_KEY: "owner MCP interface is disabled on this endpoint"}
    elif action == "ask":
        if not ENABLE_SHARE_MCP:
            return {ERROR_KEY: "read-only ask interface is disabled on this endpoint"}
    elif action == "link_slack_reply":
        if not (caller.get("is_slack") or caller["is_owner"]):
            return {ERROR_KEY: f"action {action!r} requires slack bridge or owner identity (caller={caller['arn']})"}
    else:
        return {ERROR_KEY: f"unknown action {action!r}"}

    if action == "link_slack_reply":
        try:
            return _handle_link_slack_reply(params)
        except Exception as exc:
            return {ERROR_KEY: f"{type(exc).__name__}: {exc}"}

    cipher = _get_cipher()
    try:
        if action == "ingest":
            return _handle_ingest(params)
        if action == "delete_units":
            return _handle_delete_units(params)
        if action == "delete_ranges":
            return _handle_delete_ranges(params)
        if action == "ask":
            return _handle_ask(cipher, caller, params)
        if action == "resolve_citation":
            return _handle_resolve_citation(cipher, params)
        if action == "get_conversation":
            return _handle_get_conversation(cipher, params)
        if action == "search_transcripts":
            hits = _hybrid_search(
                cipher,
                str(params.get("query", "")),
                topk=int(params.get("limit", 10)),
                source=str(params.get("source", "all")),
                repo=params.get("repo"),
                sender=params.get("sender"),
                per_unit=int(params.get("per_unit", 1)),
            )
            if not hits:
                return {"text": f"No matches for {params.get('query', '')!r}.", "hits": []}
            lines = [f"{len(hits)} match(es) in {OWNER}'s cloud archive:\n"]
            for h in hits:
                snippet = h["text"].replace("\n", " ")[:300]
                lines.append(
                    f"- [{h['source']}] {h['unit_name'] or '(untitled)'} "
                    f"(uuid={h['unit_id']}, sender={h['sender']}, msg_idx={h['msg_idx']}, score={h['score']:.4f})\n"
                    f"  {snippet}"
                )
            return {"text": "\n".join(lines), "hits": hits}
        if action == "search_history":
            q = str(params.get("query", ""))
            lim = int(params.get("limit", 10))
            ins = _hybrid_search(cipher, q, topk=lim, source="dream")
            raw = _hybrid_search(cipher, q, topk=lim, source="all")
            lines = ["=== INSIGHTS ==="]
            if ins:
                for h in ins:
                    lines.append(f"- {h['text'][:300]} (uuid={h['unit_id']}, score={h['score']:.4f})")
            else:
                lines.append("(no matching insights)")
            lines.append("\n=== RAW TRANSCRIPTS ===")
            if raw:
                for h in raw:
                    snippet = h["text"].replace("\n", " ")[:300]
                    lines.append(
                        f"- [{h['source']}] {h['unit_name'] or '(untitled)'} "
                        f"(uuid={h['unit_id']}, sender={h['sender']}, msg_idx={h['msg_idx']}, score={h['score']:.4f})\n"
                        f"  {snippet}"
                    )
            else:
                lines.append("(no matching transcripts)")
            return {"text": "\n".join(lines), "insights": ins, "raw": raw}
    except (ValueError, PermissionError) as exc:
        return {ERROR_KEY: f"{type(exc).__name__}: {exc}"}
    return {ERROR_KEY: "unhandled action"}

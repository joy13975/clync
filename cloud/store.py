"""Every SQL statement of clync-share, run by the per-owner db-proxy (`dbproxy.py`).

Functions take a psycopg connection (dict_row, search_path already set to the owner's
schema) plus plain JSON-able arguments, and return plain JSON-able values. Only
ciphertext, HMAC facets and vector literals pass through; there is no key material here.
"""
from __future__ import annotations

import json
from typing import Any

import psycopg

PRE_TOPK = 50
RRF_K = 60
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 800
EXACT_SELECTION_MAX = 30000
# A synchronous Lambda response is capped at 6 MiB; leave room for the JSON envelope.
PAGE_MAX_BYTES = 5 * 1024 * 1024
PAGE_MAX_ROWS = 1000


def ensure_schema(con: psycopg.Connection, *, dense_dim: int, sparse_dim: int) -> None:
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS units (
            unit_id       text PRIMARY KEY,
            source_hmac   text NOT NULL,
            kind_hmac     text NOT NULL,
            repo_hmac     text,
            project_hmac  text,
            updated_at    timestamptz,
            meta_ct       text NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            unit_id       text NOT NULL REFERENCES units(unit_id) ON DELETE CASCADE,
            msg_idx       int NOT NULL,
            sender_hmac   text,
            created_at    timestamptz,
            payload_ct    text NOT NULL,
            PRIMARY KEY (unit_id, msg_idx)
        );
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id      text PRIMARY KEY,
            unit_id       text NOT NULL REFERENCES units(unit_id) ON DELETE CASCADE,
            source_hmac   text NOT NULL,
            repo_hmac     text,
            project_hmac  text,
            sender_hmac   text,
            lang_hmac     text,
            msg_idx       int,
            chunk_idx     int,
            updated_at    timestamptz,
            payload_ct    text NOT NULL,
            dense         vector({int(dense_dim)}) NOT NULL,
            sparse        sparsevec({int(sparse_dim)}) NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_unit ON chunks(unit_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_hmac);
        CREATE INDEX IF NOT EXISTS idx_chunks_repo ON chunks(repo_hmac);
        CREATE INDEX IF NOT EXISTS idx_chunks_updated ON chunks(updated_at);
        CREATE TABLE IF NOT EXISTS citations (
            handle        text PRIMARY KEY,
            created_at    timestamptz NOT NULL DEFAULT now(),
            caller_hmac   text NOT NULL,
            payload_ct    text NOT NULL
        );
        CREATE TABLE IF NOT EXISTS last_ingest (
            only_row      boolean PRIMARY KEY DEFAULT true CHECK (only_row),
            at            timestamptz NOT NULL
        );
        """
    )
    con.commit()


def drop_hnsw(con: psycopg.Connection) -> None:
    con.execute("DROP INDEX IF EXISTS idx_chunks_dense_hnsw")
    con.execute("DROP INDEX IF EXISTS idx_chunks_sparse_hnsw")
    con.commit()


def ensure_hnsw(con: psycopg.Connection, *, dense_dim: int) -> None:
    existing = {
        r["indexname"]
        for r in con.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND tablename = 'chunks'"
        ).fetchall()
    }
    if "idx_chunks_dense_hnsw" not in existing or "idx_chunks_sparse_hnsw" not in existing:
        con.execute("SET LOCAL maintenance_work_mem = '2GB'")
        con.execute("SET LOCAL max_parallel_maintenance_workers = 4")
    if "idx_chunks_dense_hnsw" not in existing:
        con.execute(
            f"CREATE INDEX idx_chunks_dense_hnsw ON chunks USING hnsw "
            f"((dense::halfvec({int(dense_dim)})) halfvec_cosine_ops) "
            f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})"
        )
    if "idx_chunks_sparse_hnsw" not in existing:
        con.execute(
            f"CREATE INDEX idx_chunks_sparse_hnsw ON chunks USING hnsw "
            f"(sparse sparsevec_ip_ops) "
            f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})"
        )
    con.commit()
    con.execute("ANALYZE chunks")
    con.commit()


def search(
    con: psycopg.Connection,
    *,
    dense_dim: int,
    qd: str,
    qs: str | None,
    qlang: str,
    source_hmac: str,
    exclude_source: bool,
    repo_hmac: str | None,
    sender_hmacs: list[str] | None,
    per_unit: int,
    since: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid dense+sparse RRF over `chunks`; `qd`/`qs` are already-rotated vector literals."""
    params: dict[str, Any] = {"qd": qd, "qlang": qlang, "per_unit": max(1, int(per_unit)), "src": source_hmac}
    conds = ["source_hmac <> %(src)s" if exclude_source else "source_hmac = %(src)s"]
    if repo_hmac:
        conds.append("repo_hmac = %(repo)s")
        params["repo"] = repo_hmac
    if sender_hmacs:
        conds.append("sender_hmac = ANY(%(senders)s)")
        params["senders"] = sender_hmacs
    if since:
        conds.append("updated_at >= %(since)s::timestamptz")
        params["since"] = since
    where = "WHERE " + " AND ".join(conds)

    n_sel = con.execute(
        f"SELECT count(*) AS n FROM (SELECT 1 FROM chunks {where} LIMIT {EXACT_SELECTION_MAX + 1}) s",
        params,
    ).fetchone()["n"]
    exact = n_sel <= EXACT_SELECTION_MAX
    if qs:
        params["qs"] = qs

    if not exact:
        con.execute(
            "SELECT set_config('hnsw.ef_search', %s, true), "
            "set_config('hnsw.iterative_scan', 'strict_order', true), "
            "set_config('enable_seqscan', 'off', true), "
            "set_config('enable_bitmapscan', 'off', true), "
            "set_config('enable_sort', 'off', true)",
            (str(HNSW_EF_SEARCH),),
        )
        d_dist = f"(dense::halfvec({int(dense_dim)})) <=> (%(qd)s::halfvec({int(dense_dim)}))"
        s_dist = "sparse <#> %(qs)s::sparsevec"
    else:
        d_dist = "(dense <=> %(qd)s::vector) + 0"
        s_dist = "(sparse <#> %(qs)s::sparsevec) + 0"

    ctes = [
        f"d AS (SELECT chunk_id, row_number() OVER (ORDER BY distance) rnk "
        f"FROM (SELECT chunk_id, {d_dist} AS distance FROM chunks {where} ORDER BY distance LIMIT {PRE_TOPK}) sl)"
    ]
    unions = ["SELECT * FROM d"]
    if qs:
        ctes.append(
            f"s AS (SELECT chunk_id, row_number() OVER (ORDER BY distance) rnk "
            f"FROM (SELECT chunk_id, {s_dist} AS distance FROM chunks {where} ORDER BY distance LIMIT {PRE_TOPK}) sl)"
        )
        unions.append("SELECT * FROM s")
    ctes.append(
        f"fused AS (SELECT chunk_id, SUM(1.0 / ({RRF_K} + rnk)) AS rrf "
        f"FROM ({' UNION ALL '.join(unions)}) u GROUP BY chunk_id)"
    )
    ctes.append(
        "scored AS MATERIALIZED ("
        "SELECT c.chunk_id, c.unit_id, c.msg_idx, c.chunk_idx, c.payload_ct, c.updated_at, "
        "1 - (c.dense <=> %(qd)s::vector) AS dense_sim, "
        "f.rrf * (1.0 "
        "+ CASE WHEN c.updated_at IS NULL THEN 0 "
        "       ELSE 0.10 * exp(-GREATEST(0, EXTRACT(EPOCH FROM (now() - c.updated_at))) / (86400.0 * 180)) END "
        "+ CASE WHEN c.lang_hmac = %(qlang)s THEN 0.05 ELSE 0 END) AS score "
        "FROM fused f JOIN chunks c ON c.chunk_id = f.chunk_id)"
    )
    ctes.append(
        "ranked AS (SELECT chunk_id, unit_id, msg_idx, chunk_idx, payload_ct, updated_at, score, dense_sim, "
        "row_number() OVER (PARTITION BY unit_id ORDER BY score DESC) rn FROM scored)"
    )
    sql = (
        "WITH "
        + ",\n".join(ctes)
        + "\nSELECT chunk_id, unit_id, msg_idx, chunk_idx, payload_ct, updated_at, score, dense_sim "
        "FROM ranked WHERE rn <= %(per_unit)s"
    )
    rows = con.execute(sql, params).fetchall()
    con.rollback()
    return [
        {
            "chunk_id": r["chunk_id"],
            "unit_id": r["unit_id"],
            "msg_idx": r["msg_idx"],
            "chunk_idx": r["chunk_idx"],
            "payload_ct": r["payload_ct"],
            "date": r["updated_at"].date().isoformat() if r["updated_at"] else None,
            "score": float(r["score"]),
            "dense_sim": float(r["dense_sim"]),
        }
        for r in rows
    ]


def recent_chunks(
    con: psycopg.Connection,
    *,
    source_hmac: str,
    exclude_source: bool,
    sender_hmacs: list[str] | None,
    since: str | None,
    limit: int,
    per_unit: int,
) -> list[dict[str, Any]]:
    """Newest chunks ordered by `updated_at DESC, msg_idx DESC`, capped per unit."""
    lim = max(1, min(int(limit), 100))
    pu = max(1, min(int(per_unit), 5))
    params: dict[str, Any] = {"src": source_hmac, "lim": lim, "per_unit": pu}
    conds = ["updated_at IS NOT NULL", "source_hmac <> %(src)s" if exclude_source else "source_hmac = %(src)s"]
    if sender_hmacs:
        conds.append("sender_hmac = ANY(%(senders)s)")
        params["senders"] = sender_hmacs
    if since:
        conds.append("updated_at >= %(since)s::timestamptz")
        params["since"] = since
    where = "WHERE " + " AND ".join(conds)
    rows = con.execute(
        f"WITH ranked AS ("
        f"  SELECT chunk_id, unit_id, msg_idx, chunk_idx, payload_ct, updated_at, "
        f"         row_number() OVER (PARTITION BY unit_id ORDER BY updated_at DESC, msg_idx DESC NULLS LAST, chunk_idx ASC) AS rn "
        f"  FROM chunks {where}"
        f") "
        f"SELECT chunk_id, unit_id, msg_idx, chunk_idx, payload_ct, updated_at "
        f"FROM ranked WHERE rn <= %(per_unit)s "
        f"ORDER BY updated_at DESC, msg_idx DESC NULLS LAST LIMIT %(lim)s",
        params,
    ).fetchall()
    con.rollback()
    return [
        {
            "chunk_id": r["chunk_id"],
            "unit_id": r["unit_id"],
            "msg_idx": r["msg_idx"],
            "chunk_idx": r["chunk_idx"],
            "payload_ct": r["payload_ct"],
            "date": r["updated_at"].date().isoformat() if r["updated_at"] else None,
        }
        for r in rows
    ]


def answering(con: psycopg.Connection, *, targets: list[dict[str, Any]], lookback: int) -> list[list[dict[str, Any]]]:
    """For each target, the `lookback` messages just before its msg_idx, newest first."""
    out = []
    for t in targets:
        rows = con.execute(
            "SELECT msg_idx, payload_ct FROM messages WHERE unit_id = %s AND msg_idx BETWEEN %s AND %s "
            "ORDER BY msg_idx DESC",
            (t["unit_id"], max(0, t["msg_idx"] - lookback), t["msg_idx"] - 1),
        ).fetchall()
        out.append([{"msg_idx": r["msg_idx"], "payload_ct": r["payload_ct"]} for r in rows])
    con.rollback()
    return out


def insert_citations(con: psycopg.Connection, *, rows: list[dict[str, str]]) -> int:
    for r in rows:
        con.execute(
            "INSERT INTO citations (handle, caller_hmac, payload_ct) VALUES (%s, %s, %s)",
            (r["handle"], r["caller_hmac"], r["payload_ct"]),
        )
    con.commit()
    return len(rows)


def get_citation(con: psycopg.Connection, *, handle: str) -> dict[str, str] | None:
    row = con.execute("SELECT handle, created_at, payload_ct FROM citations WHERE handle = %s", (handle,)).fetchone()
    con.rollback()
    if not row:
        return None
    return {"handle": row["handle"], "created_at": row["created_at"].isoformat(), "payload_ct": row["payload_ct"]}


def last_push(con: psycopg.Connection) -> str | None:
    """ISO time of the latest successful ingest, or None when this schema has never had one."""
    present = con.execute("SELECT to_regclass('last_ingest') IS NOT NULL AS present").fetchone()["present"]
    row = con.execute("SELECT at FROM last_ingest").fetchone() if present else None
    con.rollback()
    return row["at"].isoformat() if row else None


def get_unit(con: psycopg.Connection, *, unit_id: str) -> dict[str, str] | None:
    row = con.execute("SELECT unit_id, meta_ct FROM units WHERE unit_id = %s", (unit_id,)).fetchone()
    con.rollback()
    return {"unit_id": row["unit_id"], "meta_ct": row["meta_ct"]} if row else None


def messages(
    con: psycopg.Connection,
    *,
    unit_id: str,
    from_idx: int | None,
    to_idx: int | None,
    sender_hmacs: list[str] | None,
    limit: int | None,
) -> dict[str, Any]:
    """One page of a unit's messages in msg_idx order, within PAGE_MAX_BYTES.

    `next_idx` is the msg_idx to resume from, or None when the range is exhausted. A single
    message larger than the page budget raises rather than being cut.
    """
    conds = ["unit_id = %s"]
    vals: list[Any] = [unit_id]
    if from_idx is not None:
        conds.append("msg_idx >= %s")
        vals.append(int(from_idx))
    if to_idx is not None:
        conds.append("msg_idx <= %s")
        vals.append(int(to_idx))
    if sender_hmacs:
        conds.append("sender_hmac = ANY(%s)")
        vals.append(sender_hmacs)
    rows_wanted = PAGE_MAX_ROWS if limit is None else min(int(limit), PAGE_MAX_ROWS)
    fetched = con.execute(
        f"SELECT msg_idx, payload_ct FROM messages WHERE {' AND '.join(conds)} ORDER BY msg_idx LIMIT {rows_wanted + 1}",
        vals,
    ).fetchall()
    con.rollback()
    page: list[dict[str, Any]] = []
    used = 0
    for r in fetched[:rows_wanted]:
        size = len(r["payload_ct"]) + 64
        if size > PAGE_MAX_BYTES:
            raise ValueError(
                f"message {unit_id}:{r['msg_idx']} is {size} bytes, over the {PAGE_MAX_BYTES}-byte response cap"
            )
        if used + size > PAGE_MAX_BYTES:
            return {"rows": page, "next_idx": r["msg_idx"]}
        used += size
        page.append({"msg_idx": r["msg_idx"], "payload_ct": r["payload_ct"]})
    next_idx = fetched[rows_wanted]["msg_idx"] if len(fetched) > rows_wanted else None
    return {"rows": page, "next_idx": next_idx}


def delete_units(con: psycopg.Connection, *, unit_ids: list[str]) -> int:
    """Delete units; their messages and chunks go with them through ON DELETE CASCADE."""
    deleted = con.execute("DELETE FROM units WHERE unit_id = ANY(%s)", (unit_ids,)).rowcount
    con.commit()
    return deleted


def delete_ranges(con: psycopg.Connection, *, ranges: list[dict[str, Any]]) -> dict[str, int]:
    """Delete each unit's messages and chunks with from_idx <= msg_idx <= to_idx; the unit itself stays."""
    deleted = {"messages": 0, "chunks": 0}
    for r in ranges:
        for table in deleted:
            deleted[table] += con.execute(
                f"DELETE FROM {table} WHERE unit_id = %s AND msg_idx BETWEEN %s AND %s",
                (r["unit_id"], int(r["from_idx"]), int(r["to_idx"])),
            ).rowcount
    con.commit()
    return deleted


def _copy_upsert(con: psycopg.Connection, lines: list[str], *, dense_dim: int, sparse_dim: int) -> dict[str, int]:
    unit_rows: list[tuple[Any, ...]] = []
    msg_rows: list[tuple[Any, ...]] = []
    chunk_rows: list[tuple[Any, ...]] = []
    for line in lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec["t"]
        if kind == "unit":
            unit_rows.append(
                (
                    rec["unit_id"],
                    rec["source_hmac"],
                    rec["kind_hmac"],
                    rec.get("repo_hmac"),
                    rec.get("project_hmac"),
                    rec.get("updated_at"),
                    rec["meta_ct"],
                )
            )
        elif kind == "msg":
            msg_rows.append(
                (
                    rec["unit_id"],
                    rec["msg_idx"],
                    rec.get("sender_hmac"),
                    rec.get("created_at"),
                    rec["payload_ct"],
                )
            )
        elif kind == "chunk":
            chunk_rows.append(
                (
                    rec["chunk_id"],
                    rec["unit_id"],
                    rec["source_hmac"],
                    rec.get("repo_hmac"),
                    rec.get("project_hmac"),
                    rec.get("sender_hmac"),
                    rec.get("lang_hmac"),
                    rec.get("msg_idx"),
                    rec.get("chunk_idx"),
                    rec.get("updated_at"),
                    rec["payload_ct"],
                    rec["dense"],
                    rec["sparse"],
                )
            )
    counts = {"units": 0, "messages": 0, "chunks": 0}
    with con.cursor() as cur:
        if unit_rows:
            cur.execute(
                "CREATE TEMP TABLE tmp_units ("
                "unit_id text, source_hmac text, kind_hmac text, repo_hmac text, "
                "project_hmac text, updated_at timestamptz, meta_ct text) ON COMMIT DROP"
            )
            with cur.copy(
                "COPY tmp_units (unit_id, source_hmac, kind_hmac, repo_hmac, project_hmac, updated_at, meta_ct) FROM STDIN"
            ) as copy:
                for row in unit_rows:
                    copy.write_row(row)
            cur.execute(
                "INSERT INTO units (unit_id, source_hmac, kind_hmac, repo_hmac, project_hmac, updated_at, meta_ct) "
                "SELECT unit_id, source_hmac, kind_hmac, repo_hmac, project_hmac, updated_at, meta_ct FROM tmp_units "
                "ON CONFLICT (unit_id) DO UPDATE SET "
                "source_hmac=EXCLUDED.source_hmac, kind_hmac=EXCLUDED.kind_hmac, "
                "repo_hmac=EXCLUDED.repo_hmac, project_hmac=EXCLUDED.project_hmac, "
                "updated_at=EXCLUDED.updated_at, meta_ct=EXCLUDED.meta_ct"
            )
            counts["units"] = len(unit_rows)
        if msg_rows:
            cur.execute(
                "CREATE TEMP TABLE tmp_messages ("
                "unit_id text, msg_idx int, sender_hmac text, created_at timestamptz, payload_ct text) ON COMMIT DROP"
            )
            with cur.copy(
                "COPY tmp_messages (unit_id, msg_idx, sender_hmac, created_at, payload_ct) FROM STDIN"
            ) as copy:
                for row in msg_rows:
                    copy.write_row(row)
            cur.execute(
                "INSERT INTO messages (unit_id, msg_idx, sender_hmac, created_at, payload_ct) "
                "SELECT unit_id, msg_idx, sender_hmac, created_at, payload_ct FROM tmp_messages "
                "ON CONFLICT (unit_id, msg_idx) DO UPDATE SET "
                "sender_hmac=EXCLUDED.sender_hmac, created_at=EXCLUDED.created_at, payload_ct=EXCLUDED.payload_ct"
            )
            counts["messages"] = len(msg_rows)
        if chunk_rows:
            cur.execute(
                f"CREATE TEMP TABLE tmp_chunks ("
                f"chunk_id text, unit_id text, source_hmac text, repo_hmac text, project_hmac text, "
                f"sender_hmac text, lang_hmac text, msg_idx int, chunk_idx int, updated_at timestamptz, "
                f"payload_ct text, dense vector({int(dense_dim)}), sparse sparsevec({int(sparse_dim)})) ON COMMIT DROP"
            )
            with cur.copy(
                "COPY tmp_chunks (chunk_id, unit_id, source_hmac, repo_hmac, project_hmac, "
                "sender_hmac, lang_hmac, msg_idx, chunk_idx, updated_at, payload_ct, dense, sparse) FROM STDIN"
            ) as copy:
                for row in chunk_rows:
                    copy.write_row(row)
            cur.execute(
                "INSERT INTO chunks (chunk_id, unit_id, source_hmac, repo_hmac, project_hmac, "
                "sender_hmac, lang_hmac, msg_idx, chunk_idx, updated_at, payload_ct, dense, sparse) "
                "SELECT chunk_id, unit_id, source_hmac, repo_hmac, project_hmac, "
                "sender_hmac, lang_hmac, msg_idx, chunk_idx, updated_at, payload_ct, dense, sparse FROM tmp_chunks "
                "ON CONFLICT (chunk_id) DO UPDATE SET "
                "source_hmac=EXCLUDED.source_hmac, repo_hmac=EXCLUDED.repo_hmac, "
                "project_hmac=EXCLUDED.project_hmac, sender_hmac=EXCLUDED.sender_hmac, "
                "lang_hmac=EXCLUDED.lang_hmac, updated_at=EXCLUDED.updated_at, "
                "payload_ct=EXCLUDED.payload_ct, dense=EXCLUDED.dense, sparse=EXCLUDED.sparse "
                "WHERE chunks.dense IS DISTINCT FROM EXCLUDED.dense "
                "   OR chunks.sparse IS DISTINCT FROM EXCLUDED.sparse "
                "   OR chunks.updated_at IS DISTINCT FROM EXCLUDED.updated_at "
                "   OR chunks.source_hmac IS DISTINCT FROM EXCLUDED.source_hmac "
                "   OR chunks.repo_hmac IS DISTINCT FROM EXCLUDED.repo_hmac "
                "   OR chunks.project_hmac IS DISTINCT FROM EXCLUDED.project_hmac "
                "   OR chunks.sender_hmac IS DISTINCT FROM EXCLUDED.sender_hmac "
                "   OR chunks.lang_hmac IS DISTINCT FROM EXCLUDED.lang_hmac"
            )
            counts["chunks"] = len(chunk_rows)
    con.commit()
    return counts


def ingest(
    con: psycopg.Connection,
    *,
    batches: list[list[str]],
    dense_dim: int,
    sparse_dim: int,
    ensure_hnsw_after: bool,
    drop_hnsw_first: bool,
) -> dict[str, Any]:
    """Create the schema, optionally drop HNSW, upsert each NDJSON batch, optionally build HNSW."""
    ensure_schema(con, dense_dim=dense_dim, sparse_dim=sparse_dim)
    if drop_hnsw_first:
        drop_hnsw(con)
    counts = {"units": 0, "messages": 0, "chunks": 0}
    for lines in batches:
        for k, v in _copy_upsert(con, lines, dense_dim=dense_dim, sparse_dim=sparse_dim).items():
            counts[k] += v
    if ensure_hnsw_after:
        ensure_hnsw(con, dense_dim=dense_dim)
    con.execute(
        "INSERT INTO last_ingest (at) VALUES (now()) ON CONFLICT (only_row) DO UPDATE SET at = EXCLUDED.at"
    )
    con.commit()
    return {"ok": True, "ingested": counts, "hnsw_ensured": ensure_hnsw_after}

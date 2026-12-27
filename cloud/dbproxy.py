"""Per-owner db-proxy Lambda: the only code that talks to the owner's Postgres schema.

Runs in the data account's VPC and sees ciphertext only. The share Lambda invokes it with
`{"op": <name>, "args": {...}}`; each op is a function in `store.py`. Who may invoke it and
which database user it connects as are fixed by this function's resource policy and role,
so no caller identity is checked here.
"""
from __future__ import annotations

import gzip
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

import boto3
import psycopg
from psycopg.rows import dict_row

import store

SCHEMA_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
DOWNLOAD_TIMEOUT_SECS = 120
STOPPED_CLUSTER_STATES = frozenset({"stopping", "stopped", "starting"})


class DatabaseUnavailable(RuntimeError):
    """The database cluster is stopped or starting, so no op can run until it is back."""

_DB_TOKEN_CACHE: tuple[float, str] | None = None


def _db_token(host: str, port: int, user: str, region: str) -> str:
    global _DB_TOKEN_CACHE
    now = time.monotonic()
    if _DB_TOKEN_CACHE is not None and _DB_TOKEN_CACHE[0] > now:
        return _DB_TOKEN_CACHE[1]
    rds = boto3.client("rds", region_name=region)
    token = rds.generate_db_auth_token(DBHostname=host, Port=port, DBUsername=user, Region=region)
    _DB_TOKEN_CACHE = (now + 600.0, token)
    return token


def _connect() -> psycopg.Connection:
    schema = os.environ["CLYNC_DB_SCHEMA"]
    if not SCHEMA_IDENT_RE.match(schema):
        raise ValueError(f"invalid schema identifier: {schema!r}")
    host = os.environ["CLYNC_DB_HOST"]
    port = int(os.environ.get("CLYNC_DB_PORT", "5432"))
    user = os.environ["CLYNC_DB_USER"]
    try:
        return psycopg.connect(
            host=host,
            port=port,
            dbname=os.environ.get("CLYNC_DB_NAME", "clync"),
            user=user,
            password=_db_token(host, port, user, os.environ["AWS_REGION"]),
            sslmode="require",
            row_factory=dict_row,
            options=f"-c search_path={schema},public",
        )
    except psycopg.OperationalError:
        cluster = _cluster()
        if cluster["Status"] in STOPPED_CLUSTER_STATES:
            raise DatabaseUnavailable(
                f"database cluster {cluster['DBClusterIdentifier']} is {cluster['Status']}"
            ) from None
        raise


def _cluster() -> dict[str, Any]:
    rds = boto3.client("rds", region_name=os.environ["AWS_REGION"])
    resource_id = os.environ["CLYNC_DB_CLUSTER_RESOURCE_ID"]
    [cluster] = rds.describe_db_clusters(Filters=[{"Name": "db-cluster-resource-id", "Values": [resource_id]}])[
        "DBClusters"
    ]
    return cluster


def _download_ndjson_gz(url: str) -> list[str]:
    if not url.startswith("https://"):
        raise ValueError("staged batch URL must be https")
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECS) as resp:
            return gzip.decompress(resp.read()).decode("utf-8").splitlines()
    except urllib.error.HTTPError as exc:
        body = exc.read()[:400].decode("utf-8", "replace")
        raise RuntimeError(f"staged batch download refused: HTTP {exc.code}: {body}") from exc


def _ingest(
    con: psycopg.Connection,
    *,
    urls: list[str],
    dense_dim: int,
    sparse_dim: int,
    ensure_hnsw: bool,
    drop_hnsw: bool,
) -> dict[str, Any]:
    return store.ingest(
        con,
        batches=[_download_ndjson_gz(u) for u in urls],
        dense_dim=dense_dim,
        sparse_dim=sparse_dim,
        ensure_hnsw_after=ensure_hnsw,
        drop_hnsw_first=drop_hnsw,
    )


OPS = {
    "ingest": _ingest,
    "delete_units": store.delete_units,
    "delete_ranges": store.delete_ranges,
    "search": store.search,
    "recent_chunks": store.recent_chunks,
    "answering": store.answering,
    "insert_citations": store.insert_citations,
    "get_citation": store.get_citation,
    "get_unit": store.get_unit,
    "last_push": store.last_push,
    "messages": store.messages,
}


def resolve_op(op: str) -> Any:
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    return OPS[op]


def lambda_handler(event: dict[str, Any], _context: Any) -> Any:
    fn = resolve_op(str(event.get("op", "")))
    with _connect() as con:
        return fn(con, **(event.get("args") or {}))

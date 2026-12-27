"""Behavior tests for Phase 2 clync-share: lite cipher, client relay, and tamper alerting."""
from __future__ import annotations

import asyncio
import importlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from mcp.server.fastmcp import FastMCP

from clync_cipher import ClyncCipher, make_citation_handle

ROOT = Path(__file__).resolve().parents[1]
SHARE_CLIENT_DIR = str(ROOT / "share-client")
CLOUD_DIR = str(ROOT / "cloud")
for _d in (SHARE_CLIENT_DIR, CLOUD_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import clync  # noqa: E402
import clync_share_client  # noqa: E402
import dbproxy  # noqa: E402
import store  # noqa: E402
import tamper_alert  # noqa: E402


def _key(seed: int = 7) -> bytes:
    return bytes((seed + i * 13) % 256 for i in range(32))


def test_aes_gcm_roundtrip_random_nonces_and_aad_binding():
    cipher = ClyncCipher(_key(1), dense_dim=16, sparse_dim=64)
    secret = "private transcript line with secrets"
    ct1 = cipher.encrypt_text(secret, aad="chunks:c1")
    ct2 = cipher.encrypt_text(secret, aad="chunks:c1")
    assert ct1 != ct2
    assert secret not in ct1
    assert cipher.decrypt_text(ct1, aad="chunks:c1") == secret
    with pytest.raises(InvalidTag):
        cipher.decrypt_text(ct1, aad="chunks:c2")


def test_dense_rotation_preserves_cosine_similarity_while_hiding_coordinates():
    cipher = ClyncCipher(_key(2), dense_dim=64, sparse_dim=128)
    rng = np.random.default_rng(123)
    a = rng.standard_normal(64).astype(np.float32)
    b = rng.standard_normal(64).astype(np.float32)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    ra = np.asarray(cipher.rotate_dense(a), dtype=np.float32)
    rb = np.asarray(cipher.rotate_dense(b), dtype=np.float32)
    assert not np.allclose(a, ra)
    assert float(ra @ rb) == pytest.approx(float(a @ b), abs=1e-5)
    assert float(np.linalg.norm(ra)) == pytest.approx(1.0, abs=1e-5)
    batch = cipher.rotate_dense_batch(np.stack([a, b]))
    assert np.allclose(batch[0], ra, atol=1e-5)
    assert np.allclose(batch[1], rb, atol=1e-5)


def test_sparse_permutation_preserves_inner_product_and_hides_token_ids():
    cipher = ClyncCipher(_key(3), dense_dim=16, sparse_dim=1000)
    q = {10: 0.7, 42: 1.5, 512: 0.4}
    d = {10: 0.9, 42: 0.5, 999: 2.0}
    pq = cipher.permute_sparse(q)
    pd = cipher.permute_sparse(d)
    assert set(pq) != set(q)
    plain_ip = sum(q[k] * d[k] for k in set(q) & set(d))
    perm_ip = sum(pq[k] * pd[k] for k in set(pq) & set(pd))
    assert perm_ip == pytest.approx(plain_ip, abs=1e-6)


def test_hmac_facet_is_deterministic_domain_separated_and_opaque():
    cipher = ClyncCipher(_key(4), dense_dim=16, sparse_dim=64)
    val = "my-secret-repo"
    h1 = cipher.hmac_facet("repo", val)
    h2 = cipher.hmac_facet("repo", val)
    h_other = cipher.hmac_facet("project", val)
    assert h1 == h2
    assert h1 != h_other
    assert val not in h1


def test_citation_handles_are_random_and_distinct():
    handles = {make_citation_handle("alice") for _ in range(20)}
    assert len(handles) == 20
    assert all(h.startswith("clync-alice-") for h in handles)


def test_connect_and_disconnect_persist_endpoint_and_enforce_owner_default(tmp_path, monkeypatch):
    monkeypatch.setenv("CLYNC_DATA_HOME", str(tmp_path))
    arn = "arn:aws:lambda:us-east-1:111122223333:function:clync-share-alice"

    def fake_invoke(fn_arn, action, params, *, profile=None, region=None):
        assert fn_arn == arn
        return {
            "owner": "alice",
            "modes": ["ask"],
            "tools": ["ask_alice"],
            "caller_arn": "arn:aws:sts::111122223333:assumed-role/TeamRole/bob",
        }

    monkeypatch.setattr(clync_share_client, "invoke_share_lambda", fake_invoke)

    with pytest.raises(RuntimeError):
        clync_share_client.connect_endpoint(arn, set_default=True)

    entry = clync_share_client.connect_endpoint(arn, profile="team-prof")
    assert entry["alias"] == "alice"
    assert clync_share_client.load_shares()["endpoints"]["alice"]["profile"] == "team-prof"
    assert clync_share_client.disconnect_endpoint("alice") is True
    assert clync_share_client.load_shares()["endpoints"] == {}


def test_register_share_tools_relays_ask_and_gates_owner_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("CLYNC_DATA_HOME", str(tmp_path))
    seen_questions: list[str] = []

    def fake_invoke(fn_arn, action, params, *, profile=None, region=None):
        seen_questions.extend(v for v in params.values() if isinstance(v, str))
        return {
            "answer": "Synthesized answer [clync-alice-deadbeef0001].",
            "citations": [{"handle": "clync-alice-deadbeef0001", "source_type": "claude_code"}],
        }

    monkeypatch.setattr(clync_share_client, "invoke_share_lambda", fake_invoke)
    ask_only = FastMCP("test-ask")
    names = clync_share_client.register_share_tools(
        ask_only,
        endpoints={
            "alice": {
                "alias": "alice",
                "arn": "arn:aws:lambda:us-east-1:111122223333:function:clync-share-alice",
                "region": "us-east-1",
                "owner": "alice",
                "modes": ["ask"],
            }
        },
    )
    assert names == ["ask_alice"]
    out = asyncio.run(
        ask_only.call_tool(
            "ask_alice",
            {"question": "What caching rule was picked?", "context": "PR #42 diff: adds Redis TTL."},
        )
    )
    rendered = "".join(c.text for c in out[0] if hasattr(c, "text")) if isinstance(out, tuple) else "".join(c.text for c in out if hasattr(c, "text"))
    assert "clync-alice-deadbeef0001" in rendered
    assert seen_questions == ["What caching rule was picked?", "PR #42 diff: adds Redis TTL."]


def test_tamper_alert_ignores_expected_decrypt_and_flags_unauthorized_events(monkeypatch):
    monkeypatch.setattr(tamper_alert, "OWNER", "alice")
    monkeypatch.setattr(tamper_alert, "WATCHED_KMS_KEY_ID", "11111111-2222-3333-4444-555555555555")
    monkeypatch.setattr(tamper_alert, "ALLOWED_KMS_ROLE_ARN", "arn:aws:iam::111122223333:role/clync-share-alice-role")
    monkeypatch.setattr(tamper_alert, "ALLOWED_OWNER_USER_IDS", {"AROAAA:alice"})
    monkeypatch.setattr(tamper_alert, "WATCHED_LAMBDA_NAME", "clync-share-alice")

    expected_decrypt = {
        "detail": {
            "eventName": "Decrypt",
            "requestParameters": {"keyId": "11111111-2222-3333-4444-555555555555"},
            "userIdentity": {
                "principalId": "AROALAMBDA:clync-share-alice",
                "sessionContext": {"sessionIssuer": {"arn": "arn:aws:iam::111122223333:role/clync-share-alice-role"}},
            },
        }
    }
    assert tamper_alert.lambda_handler(expected_decrypt, None)["alerted"] is False

    rogue_decrypt = {
        "detail": {
            "eventName": "Decrypt",
            "requestParameters": {"keyId": "11111111-2222-3333-4444-555555555555"},
            "userIdentity": {"principalId": "AROAROGUE:mallory", "arn": "arn:aws:sts::111122223333:assumed-role/Admin/mallory"},
        }
    }
    res = tamper_alert.lambda_handler(rogue_decrypt, None)
    assert res["alerted"] is True
    assert res["record"]["actor_arn"].endswith("/mallory")

    code_swap = {
        "detail": {
            "eventName": "UpdateFunctionCode20150331v2",
            "requestParameters": {"functionName": "clync-share-alice"},
            "userIdentity": {"principalId": "AROAROGUE:mallory", "arn": "arn:aws:sts::111122223333:assumed-role/PU/mallory"},
        }
    }
    assert tamper_alert.lambda_handler(code_swap, None)["alerted"] is True

    other_lambda = {
        "detail": {
            "eventName": "UpdateFunctionCode20150331v2",
            "requestParameters": {"functionName": "unrelated-service"},
            "userIdentity": {"arn": "arn:aws:sts::111122223333:assumed-role/PU/mallory"},
        }
    }
    assert tamper_alert.lambda_handler(other_lambda, None)["alerted"] is False


def test_tamper_alert_exempts_owner_routine_deploys_but_alerts_on_disabling_or_other_actors(monkeypatch):
    monkeypatch.setattr(tamper_alert, "OWNER", "alice")
    monkeypatch.setattr(tamper_alert, "WATCHED_KMS_KEY_ID", "11111111-2222-3333-4444-555555555555")
    monkeypatch.setattr(tamper_alert, "ALLOWED_OWNER_USER_IDS", {"AROAAA:alice"})
    monkeypatch.setattr(tamper_alert, "WATCHED_LAMBDA_NAME", "clync-share-alice")
    monkeypatch.setattr(tamper_alert, "WATCHED_RULE_NAME", "clync-tamper-watch-alice")

    owner = {"principalId": "AROAAA:alice", "arn": "arn:aws:sts::444455556666:assumed-role/Admin/alice"}
    other = {"principalId": "AROAROGUE:bob", "arn": "arn:aws:sts::444455556666:assumed-role/Admin/bob"}

    routine = [
        ("UpdateFunctionCode20150331v2", {"functionName": "clync-share-alice"}),
        ("UpdateFunctionConfiguration20150331v2", {"functionName": "clync-share-alice"}),
        ("PutKeyPolicy", {"keyId": "11111111-2222-3333-4444-555555555555"}),
        ("PutRule", {"name": "clync-tamper-watch-alice", "state": "ENABLED"}),
    ]
    for ev_name, params in routine:
        assert tamper_alert.lambda_handler({"detail": {"eventName": ev_name, "requestParameters": params, "userIdentity": owner}}, None)["alerted"] is False
        assert tamper_alert.lambda_handler({"detail": {"eventName": ev_name, "requestParameters": params, "userIdentity": other}}, None)["alerted"] is True

    disabling = [
        ("PutRule", {"name": "clync-tamper-watch-alice", "state": "DISABLED"}),
        ("DisableRule", {"name": "clync-tamper-watch-alice"}),
        ("DisableKey", {"keyId": "11111111-2222-3333-4444-555555555555"}),
        ("PutModelInvocationLoggingConfiguration", {}),
    ]
    for ev_name, params in disabling:
        assert tamper_alert.lambda_handler({"detail": {"eventName": ev_name, "requestParameters": params, "userIdentity": owner}}, None)["alerted"] is True


def test_tamper_alert_forwards_cross_account_in_awslogs_format_and_fails_loud(monkeypatch):
    import base64
    import gzip

    monkeypatch.setattr(tamper_alert, "OWNER", "alice")
    monkeypatch.setattr(tamper_alert, "ENV_LABEL", "dev")
    monkeypatch.setattr(tamper_alert, "WATCHED_KMS_KEY_ID", "11111111-2222-3333-4444-555555555555")
    monkeypatch.setattr(tamper_alert, "WATCHED_LOG_GROUP", "/aws/lambda/clync-tamper-alert-alice")
    monkeypatch.setattr(
        tamper_alert,
        "ALERT_FORWARDER_ARN",
        "arn:aws:lambda:us-east-1:111122223333:function:datadog-forwarder",
    )
    sent: list[dict] = []
    fail_mode = {"err": None}

    class FakeLambda:
        def invoke(self, *, FunctionName, Payload):
            sent.append({"fn": FunctionName, "payload": json.loads(Payload.decode("utf-8"))})
            body = json.dumps({"errorMessage": "boom"}).encode("utf-8")
            resp = {"Payload": type("P", (), {"read": staticmethod(lambda: body)})()}
            if fail_mode["err"]:
                resp["FunctionError"] = fail_mode["err"]
            return resp

    monkeypatch.setattr(tamper_alert.boto3, "client", lambda *_a, **_kw: FakeLambda())
    event = {
        "account": "444455556666",
        "detail": {
            "eventName": "DisableKey",
            "requestParameters": {"keyId": "11111111-2222-3333-4444-555555555555"},
            "userIdentity": {"principalId": "AROAROGUE:mallory", "arn": "arn:aws:sts::444455556666:assumed-role/Admin/mallory"},
        },
    }
    res = tamper_alert.lambda_handler(event, None)
    assert res["alerted"] is True
    assert len(sent) == 1
    assert sent[0]["fn"] == "arn:aws:lambda:us-east-1:111122223333:function:datadog-forwarder"
    envelope = json.loads(gzip.decompress(base64.b64decode(sent[0]["payload"]["awslogs"]["data"])))
    assert envelope["owner"] == "444455556666"
    assert envelope["logGroup"] == "/aws/lambda/clync-tamper-alert-alice"
    assert json.loads(envelope["logEvents"][0]["message"]) == res["record"]

    fail_mode["err"] = "Unhandled"
    with pytest.raises(RuntimeError, match="boom"):
        tamper_alert.lambda_handler(event, None)


def test_share_client_imports_without_heavy_dependencies():
    mod = importlib.reload(clync_share_client)
    assert mod is not None
    assert "torch" not in sys.modules
    assert "FlagEmbedding" not in sys.modules


@pytest.fixture
def handler(monkeypatch):
    monkeypatch.setenv("CLYNC_OWNER", "alice")
    monkeypatch.setenv("CLYNC_ASKER_ACCOUNT_ID", "111122223333")
    monkeypatch.setenv("CLYNC_DBPROXY_ARN", "arn:aws:lambda:us-east-1:444455556666:function:clync-share-dbproxy-alice")
    monkeypatch.setenv("CLYNC_OWNER_USER_IDS", "AROAOWNER:alice")
    monkeypatch.setenv("CLYNC_PUSH_USER_IDS", "AIDAPUSH")
    monkeypatch.setenv("CLYNC_ALLOWED_ROLE_PREFIXES", "arn:aws:sts::111122223333:assumed-role/TeamPU/")
    monkeypatch.setenv("CLYNC_DATA_KEY_CT_B64", "AAAA")
    monkeypatch.setenv("CLYNC_KMS_KEY_ID", "arn:aws:kms:us-east-1:444455556666:key/abc")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("CLYNC_BEDROCK_REGION", "us-west-2")
    monkeypatch.setenv("CLYNC_BEDROCK_MODEL_ID", "example.model-v1")
    import handler as mod

    return importlib.reload(mod)


def _fake_sts(monkeypatch, handler, *, account: str, arn: str, user_id: str) -> dict:
    body = (
        '<GetCallerIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetCallerIdentityResult>'
        f"<Arn>{arn}</Arn><UserId>{user_id}</UserId><Account>{account}</Account>"
        "</GetCallerIdentityResult></GetCallerIdentityResponse>"
    )

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return body.encode()

    monkeypatch.setattr(handler.urllib.request, "urlopen", lambda *a, **k: _Resp())
    return {
        "url": "https://sts.us-east-1.amazonaws.com/?Action=GetCallerIdentity&Version=2011-06-15",
        "headers": {"x-amz-date": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")},
    }


def test_verify_caller_owner_from_any_account_asker_from_asker_account_else_refused(monkeypatch, handler):
    monkeypatch.setattr(handler, "_db", lambda op, **args: None)  # a handshake also asks the proxy for the last push
    role = "arn:aws:sts::111122223333:assumed-role/TeamPU/bob"
    owner_arn = "arn:aws:sts::444455556666:assumed-role/Admin/alice"

    auth = _fake_sts(monkeypatch, handler, account="444455556666", arn=owner_arn, user_id="AROAOWNER:alice")
    assert handler._verify_caller(auth)["is_owner"] is True

    auth = _fake_sts(monkeypatch, handler, account="111122223333", arn=role, user_id="AROAPU:bob")
    caller = handler._verify_caller(auth)
    assert caller["is_owner"] is False
    hs = handler.lambda_handler({"action": "handshake", "auth": auth}, None)
    assert hs["modes"] == ["ask"]

    # Right account, role outside the allowed prefixes.
    other_role = "arn:aws:sts::111122223333:assumed-role/Other/bob"
    auth = _fake_sts(monkeypatch, handler, account="111122223333", arn=other_role, user_id="AROAOTHER:bob")
    with pytest.raises(PermissionError):
        handler._verify_caller(auth)

    # Allowed role name from an account that is neither asker nor owner.
    foreign = "arn:aws:sts::999988887777:assumed-role/TeamPU/mallory"
    auth = _fake_sts(monkeypatch, handler, account="999988887777", arn=foreign, user_id="AROAPU:mallory")
    with pytest.raises(PermissionError):
        handler._verify_caller(auth)
    assert handler.lambda_handler({"action": "handshake", "auth": auth}, None).get(handler.ERROR_KEY)


def test_lambda_handler_gates_owner_actions_and_rejects_bad_sts_host(monkeypatch, handler):
    # Rejects SSRF-style STS URL targeting a non-AWS host or non-default port before making any network request.
    for bad_url in (
        "https://evil.example/?Action=GetCallerIdentity&Version=2011-06-15",
        "https://sts.us-east-1.amazonaws.com:8443/?Action=GetCallerIdentity&Version=2011-06-15",
    ):
        bad_res = handler.lambda_handler({"action": "handshake", "auth": {"url": bad_url, "headers": {}}}, None)
        assert bad_res.get(handler.ERROR_KEY)

    # Non-owner PowerUser caller gets ask mode only; every owner action is refused.
    monkeypatch.setattr(handler, "_db", lambda op, **args: None)
    monkeypatch.setattr(
        handler,
        "_verify_caller",
        lambda _auth: {
            "account": "111122223333",
            "arn": "arn:aws:sts::111122223333:assumed-role/TeamPU/bob",
            "user_id": "AROAPU:bob",
            "is_owner": False,
            "is_push": False,
        },
    )
    hs = handler.lambda_handler({"action": "handshake", "auth": {}}, None)
    assert hs["modes"] == ["ask"]
    assert hs["tools"] == ["ask_alice"]
    for act in ("search_history", "search_transcripts", "get_conversation", "resolve_citation", "ingest", "delete_units", "delete_ranges"):
        denied = handler.lambda_handler({"action": act, "auth": {}}, None)
        assert denied.get(handler.ERROR_KEY)


PUSH_ARN = "arn:aws:iam::444455556666:user/clync-push-alice"
OWNER_ARN = "arn:aws:sts::444455556666:assumed-role/Admin/alice"
PUSH_CALLS = {
    "ingest": {"ensure_hnsw": True},
    "delete_units": {"unit_ids": ["u1"]},
    "delete_ranges": {"ranges": [{"unit_id": "u1", "from_idx": 0, "to_idx": 3}]},
}


def _calls_as(monkeypatch, handler, *, user_id, arn, action, params=None):
    """Call the handler as the given caller, with the database proxy and the cipher stubbed; returns (result, proxy ops)."""
    ops: list[str] = []

    def db(op, **args):
        ops.append(op)
        return {}

    monkeypatch.setattr(handler, "_db", db)
    monkeypatch.setattr(handler, "_get_cipher", lambda: None)
    auth = _fake_sts(monkeypatch, handler, account="444455556666", arn=arn, user_id=user_id)
    return handler.lambda_handler({"action": action, "params": params or {}, "auth": auth}, None), ops


@pytest.mark.parametrize("action", ["ask", "get_conversation", "search_transcripts", "search_history", "resolve_citation", "handshake"])
def test_the_push_identity_is_refused_every_action_that_is_not_a_push(monkeypatch, handler, action):
    result, ops = _calls_as(monkeypatch, handler, user_id="AIDAPUSH", arn=PUSH_ARN, action=action)
    assert result.get(handler.ERROR_KEY)
    assert ops == []


@pytest.mark.parametrize("action", sorted(PUSH_CALLS))
def test_the_push_identity_may_call_each_push_action(monkeypatch, handler, action):
    result, ops = _calls_as(monkeypatch, handler, user_id="AIDAPUSH", arn=PUSH_ARN, action=action, params=PUSH_CALLS[action])
    assert not result.get(handler.ERROR_KEY)
    assert ops == [action]


@pytest.mark.parametrize("action", sorted(PUSH_CALLS))
def test_the_owner_may_still_call_each_push_action(monkeypatch, handler, action):
    result, ops = _calls_as(monkeypatch, handler, user_id="AROAOWNER:alice", arn=OWNER_ARN, action=action, params=PUSH_CALLS[action])
    assert not result.get(handler.ERROR_KEY)
    assert ops == [action]


def test_the_owner_still_reaches_the_read_actions_and_the_asker_role_still_cannot_push(monkeypatch, handler):
    monkeypatch.setattr(handler, "_handle_get_conversation", lambda cipher, params: {"text": "ok"})
    result, _ = _calls_as(monkeypatch, handler, user_id="AROAOWNER:alice", arn=OWNER_ARN, action="get_conversation")
    assert result == {"text": "ok"}

    asker = "arn:aws:sts::111122223333:assumed-role/TeamPU/bob"
    monkeypatch.setattr(handler, "_verify_caller", lambda _a: {"account": "111122223333", "arn": asker, "user_id": "AROAPU:bob", "is_owner": False, "is_push": False})
    result, ops = _calls_as(monkeypatch, handler, user_id="AROAPU:bob", arn=asker, action="ingest", params=PUSH_CALLS["ingest"])
    assert result.get(handler.ERROR_KEY) and ops == []


def test_the_handler_refuses_to_start_without_the_push_identity_setting(monkeypatch, handler):
    monkeypatch.delenv("CLYNC_PUSH_USER_IDS")
    with pytest.raises(KeyError, match="CLYNC_PUSH_USER_IDS"):
        importlib.reload(handler)


def test_dbproxy_refuses_unknown_op():
    with pytest.raises(ValueError, match="unknown op"):
        dbproxy.lambda_handler({"op": "drop_everything", "args": {}}, None)


DIM_D, DIM_S = 8, 32


def _ndjson_batch() -> list[str]:
    def vec(i: int) -> str:
        return "[" + ",".join("1" if k == i else "0" for k in range(DIM_D)) + "]"

    recs = [
        {"t": "unit", "unit_id": "u1", "source_hmac": "src", "kind_hmac": "k", "meta_ct": "unit-meta-ct",
         "updated_at": "2026-11-01T00:00:00+00:00"},
        *(
            {"t": "msg", "unit_id": "u1", "msg_idx": i, "sender_hmac": "snd", "payload_ct": f"msg-ct-{i}"}
            for i in range(3)
        ),
        {"t": "chunk", "chunk_id": "chunk-a", "unit_id": "u1", "source_hmac": "src", "sender_hmac": "snd",
         "msg_idx": 0, "chunk_idx": 0, "updated_at": "2026-11-01T00:00:00+00:00", "payload_ct": "chunk-a-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
        {"t": "chunk", "chunk_id": "chunk-b", "unit_id": "u1", "source_hmac": "src", "sender_hmac": "snd",
         "msg_idx": 1, "chunk_idx": 1, "updated_at": "2026-11-01T00:00:00+00:00", "payload_ct": "chunk-b-ct",
         "dense": vec(1), "sparse": "{2:1}/" + str(DIM_S)},
    ]
    return [json.dumps(r) for r in recs]


@pytest.fixture
def owner_schema(pg_test_db):
    con = clync.connect_pg()
    con.execute("CREATE SCHEMA share_roundtrip")
    con.execute("SET search_path = share_roundtrip, public")
    con.commit()
    yield con
    con.rollback()
    con.execute("DROP SCHEMA share_roundtrip CASCADE")
    con.commit()
    con.close()


def _search_args(**over):
    args = dict(
        dense_dim=DIM_D,
        qd="[" + ",".join("1" if k == 0 else "0" for k in range(DIM_D)) + "]",
        qs="{1:1}/" + str(DIM_S),
        qlang="en",
        source_hmac="src",
        exclude_source=False,
        repo_hmac=None,
        sender_hmacs=None,
        per_unit=1,
    )
    return {**args, **over}


@pytest.mark.parametrize("exact_max", [30000, 0], ids=["exact-scan", "hnsw-scan"])
def test_store_roundtrip_ingest_search_read_through_proxy_ops(owner_schema, monkeypatch, exact_max):
    con = owner_schema
    monkeypatch.setattr(store, "EXACT_SELECTION_MAX", exact_max)
    monkeypatch.setattr(dbproxy, "_download_ndjson_gz", lambda url: _ndjson_batch())

    res = dbproxy.resolve_op("ingest")(
        con, urls=["https://staged.example/batch"], dense_dim=DIM_D, sparse_dim=DIM_S, ensure_hnsw=True, drop_hnsw=False
    )
    assert res["ingested"] == {"units": 1, "messages": 3, "chunks": 2}
    assert res["hnsw_ensured"] is True

    rows = store.search(con, **_search_args())
    assert [r["chunk_id"] for r in rows] == ["chunk-a"]
    assert rows[0]["payload_ct"] == "chunk-a-ct"
    assert rows[0]["date"] == "2026-11-01"

    both = store.search(con, **_search_args(per_unit=2))
    assert {r["chunk_id"] for r in both} == {"chunk-a", "chunk-b"}
    assert store.search(con, **_search_args(source_hmac="other")) == []
    assert store.search(con, **_search_args(exclude_source=True)) == []
    assert store.search(con, **_search_args(sender_hmacs=["nobody"])) == []

    assert store.get_unit(con, unit_id="u1") == {"unit_id": "u1", "meta_ct": "unit-meta-ct"}
    assert store.get_unit(con, unit_id="missing") is None
    before = store.answering(con, targets=[{"unit_id": "u1", "msg_idx": 2}], lookback=1)
    assert before == [[{"msg_idx": 1, "payload_ct": "msg-ct-1"}]]

    assert store.insert_citations(con, rows=[{"handle": "h1", "caller_hmac": "c", "payload_ct": "cit-ct"}]) == 1
    cit = store.get_citation(con, handle="h1")
    assert cit["payload_ct"] == "cit-ct" and cit["created_at"]
    assert store.get_citation(con, handle="nope") is None


def test_store_search_since_and_recent_chunks_order_newest_first(owner_schema, monkeypatch):
    con = owner_schema

    def vec(hot: int) -> str:
        return "[" + ",".join("1" if k == hot else "0" for k in range(DIM_D)) + "]"

    recs = [
        {"t": "unit", "unit_id": "u-old", "source_hmac": "src", "kind_hmac": "k", "meta_ct": "m-old",
         "updated_at": "2026-10-01T00:00:00+00:00"},
        {"t": "unit", "unit_id": "u-mid", "source_hmac": "src", "kind_hmac": "k", "meta_ct": "m-mid",
         "updated_at": "2026-11-25T00:00:00+00:00"},
        {"t": "unit", "unit_id": "u-new", "source_hmac": "src", "kind_hmac": "k", "meta_ct": "m-new",
         "updated_at": "2026-11-30T12:00:00+00:00"},
        {"t": "unit", "unit_id": "u-dream", "source_hmac": "dream-src", "kind_hmac": "k", "meta_ct": "m-dream",
         "updated_at": "2026-12-01T00:00:00+00:00"},
        {"t": "chunk", "chunk_id": "c-old", "unit_id": "u-old", "source_hmac": "src", "sender_hmac": "owner",
         "msg_idx": 0, "chunk_idx": 0, "updated_at": "2026-10-01T00:00:00+00:00", "payload_ct": "old-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
        {"t": "chunk", "chunk_id": "c-mid", "unit_id": "u-mid", "source_hmac": "src", "sender_hmac": "owner",
         "msg_idx": 0, "chunk_idx": 0, "updated_at": "2026-11-25T00:00:00+00:00", "payload_ct": "mid-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
        {"t": "chunk", "chunk_id": "c-new-1", "unit_id": "u-new", "source_hmac": "src", "sender_hmac": "owner",
         "msg_idx": 1, "chunk_idx": 0, "updated_at": "2026-11-30T12:00:00+00:00", "payload_ct": "new-1-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
        {"t": "chunk", "chunk_id": "c-new-2", "unit_id": "u-new", "source_hmac": "src", "sender_hmac": "owner",
         "msg_idx": 4, "chunk_idx": 0, "updated_at": "2026-11-30T12:00:00+00:00", "payload_ct": "new-2-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
        {"t": "chunk", "chunk_id": "c-dream", "unit_id": "u-dream", "source_hmac": "dream-src", "sender_hmac": "dream",
         "msg_idx": 0, "chunk_idx": 0, "updated_at": "2026-12-01T00:00:00+00:00", "payload_ct": "dream-ct",
         "dense": vec(0), "sparse": "{1:1}/" + str(DIM_S)},
    ]
    monkeypatch.setattr(dbproxy, "_download_ndjson_gz", lambda url: [json.dumps(r) for r in recs])
    dbproxy.resolve_op("ingest")(
        con, urls=["https://staged.example/batch"], dense_dim=DIM_D, sparse_dim=DIM_S, ensure_hnsw=False, drop_hnsw=False
    )

    since_rows = store.search(con, **_search_args(since="2026-11-20T00:00:00+00:00"))
    assert {r["chunk_id"] for r in since_rows} == {"c-mid", "c-new-1"} or {r["unit_id"] for r in since_rows} == {"u-mid", "u-new"}
    assert "u-old" not in {r["unit_id"] for r in since_rows}

    recent = dbproxy.resolve_op("recent_chunks")(
        con,
        source_hmac="dream-src",
        exclude_source=True,
        sender_hmacs=["owner"],
        since="2026-11-20T00:00:00+00:00",
        limit=10,
        per_unit=1,
    )
    assert [r["chunk_id"] for r in recent] == ["c-new-2", "c-mid"]
    assert [r["date"] for r in recent] == ["2026-11-30", "2026-11-25"]


def test_deleting_a_unit_through_the_proxy_removes_its_chunks_and_messages_from_search(owner_schema, monkeypatch):
    con = owner_schema
    other_unit = [
        {"t": "unit", "unit_id": "u2", "source_hmac": "src", "kind_hmac": "k", "meta_ct": "u2-meta"},
        {"t": "msg", "unit_id": "u2", "msg_idx": 0, "sender_hmac": "snd", "payload_ct": "u2-msg"},
        {"t": "chunk", "chunk_id": "chunk-c", "unit_id": "u2", "source_hmac": "src", "sender_hmac": "snd",
         "msg_idx": 0, "chunk_idx": 0, "payload_ct": "chunk-c-ct",
         "dense": "[" + ",".join("1" if k == 2 else "0" for k in range(DIM_D)) + "]", "sparse": "{3:1}/" + str(DIM_S)},
    ]
    monkeypatch.setattr(dbproxy, "_download_ndjson_gz", lambda url: _ndjson_batch() + [json.dumps(r) for r in other_unit])
    dbproxy.resolve_op("ingest")(
        con, urls=["https://staged.example/batch"], dense_dim=DIM_D, sparse_dim=DIM_S, ensure_hnsw=True, drop_hnsw=False
    )
    assert {r["chunk_id"] for r in store.search(con, **_search_args(per_unit=2))} == {"chunk-a", "chunk-b", "chunk-c"}

    assert dbproxy.resolve_op("delete_units")(con, unit_ids=["u1", "not-pushed"]) == 1

    assert [r["chunk_id"] for r in store.search(con, **_search_args(per_unit=2))] == ["chunk-c"]
    assert store.get_unit(con, unit_id="u1") is None
    assert store.messages(con, unit_id="u1", from_idx=None, to_idx=None, sender_hmacs=None, limit=None)["rows"] == []
    assert store.get_unit(con, unit_id="u2") is not None


def test_deleting_a_message_range_through_the_proxy_leaves_only_the_other_segments_chunks_in_search(
    owner_schema, monkeypatch
):
    con = owner_schema
    monkeypatch.setattr(dbproxy, "_download_ndjson_gz", lambda url: _ndjson_batch())
    dbproxy.resolve_op("ingest")(
        con, urls=["https://staged.example/batch"], dense_dim=DIM_D, sparse_dim=DIM_S, ensure_hnsw=True, drop_hnsw=False
    )
    both = {r["chunk_id"] for r in store.search(con, **_search_args(per_unit=2))}
    assert both == {"chunk-a", "chunk-b"}  # chunk-a is message 0, chunk-b is message 1; message 2 has no chunk

    # one segment is message 0 and the next is message 1 to the end: remove the first
    deleted = dbproxy.resolve_op("delete_ranges")(con, ranges=[{"unit_id": "u1", "from_idx": 0, "to_idx": 0}])

    assert deleted == {"messages": 1, "chunks": 1}
    assert [r["chunk_id"] for r in store.search(con, **_search_args(per_unit=2))] == ["chunk-b"]
    kept = store.messages(con, unit_id="u1", from_idx=None, to_idx=None, sender_hmacs=None, limit=None)["rows"]
    assert [r["msg_idx"] for r in kept] == [1, 2]
    assert store.get_unit(con, unit_id="u1") is not None


def test_store_messages_pages_by_msg_idx_and_refuses_an_oversize_message(owner_schema, monkeypatch):
    con = owner_schema
    store.ensure_schema(con, dense_dim=DIM_D, sparse_dim=DIM_S)
    lines = _ndjson_batch()[:1] + [
        json.dumps({"t": "msg", "unit_id": "u1", "msg_idx": i, "sender_hmac": "snd", "payload_ct": "x" * 100})
        for i in range(3)
    ]
    store._copy_upsert(con, lines, dense_dim=DIM_D, sparse_dim=DIM_S)

    # A budget that fits one 100-char message but not two.
    monkeypatch.setattr(store, "PAGE_MAX_BYTES", 200)
    seen, from_idx = [], None
    while True:
        page = store.messages(con, unit_id="u1", from_idx=from_idx, to_idx=None, sender_hmacs=None, limit=None)
        assert len(page["rows"]) == 1
        seen += [r["msg_idx"] for r in page["rows"]]
        if page["next_idx"] is None:
            break
        from_idx = page["next_idx"]
    assert seen == [0, 1, 2]

    monkeypatch.setattr(store, "PAGE_MAX_BYTES", 50)
    with pytest.raises(ValueError, match="response cap"):
        store.messages(con, unit_id="u1", from_idx=None, to_idx=None, sender_hmacs=None, limit=None)


SLACK_BRIDGE_ARN = "arn:aws:sts::444455556666:assumed-role/clync-share-slack-alice-role/clync-share-slack-alice"


def test_slack_bridge_role_may_only_call_ask_and_slack_format_strips_slots_while_logging_citations(monkeypatch, handler):
    import clync_cipher

    monkeypatch.setattr(handler, "SLACK_ROLE_PREFIX", "arn:aws:sts::444455556666:assumed-role/clync-share-slack-alice-role/")
    for forbidden in ("handshake", "get_conversation", "search_transcripts", "search_history", "resolve_citation", "ingest"):
        res, ops = _calls_as(monkeypatch, handler, user_id="AROASLACK:bot", arn=SLACK_BRIDGE_ARN, action=forbidden)
        assert res.get(handler.ERROR_KEY) and ops == []

    converse_calls: list[dict] = []
    db_calls: list[tuple[str, dict]] = []

    def fake_db(op, **args):
        db_calls.append((op, args))
        return {}

    s3_puts: list[dict] = []

    class _FakeAWS:
        def converse(self, **kwargs):
            converse_calls.append(kwargs)
            if len(converse_calls) == 1:
                return {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "content": [
                                {"toolUse": {"toolUseId": "t1", "name": handler.TOOL_SEARCH, "input": {"query": "EC2 serverless"}}}
                            ]
                        }
                    },
                }
            return {
                "stopReason": "end_turn",
                "output": {"message": {"content": [{"text": "**Ship it.**\n\n• Keep it simple [S1]"}]}},
            }

        def get_object(self, **kwargs):
            raise handler.ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")

        def put_object(self, **kwargs):
            s3_puts.append(kwargs)
            return {}

    monkeypatch.setattr(handler, "_PERSONA_CACHE", None)
    monkeypatch.setattr(handler, "STAGING_BUCKET", "owner-bucket")
    monkeypatch.setattr(handler, "_db", fake_db)
    monkeypatch.setattr(handler, "_get_cipher", lambda: clync_cipher.ClyncCipher(b"\x01" * 32))
    monkeypatch.setattr(handler, "_assert_bedrock_logging_off", lambda: None)
    monkeypatch.setattr(handler, "_answering", lambda cipher, hits: {})
    monkeypatch.setattr(
        handler,
        "_hybrid_search",
        lambda cipher, query, **kw: [
            {
                "chunk_id": "c1",
                "unit_id": "u1",
                "msg_idx": 0,
                "source": "claude_code",
                "unit_name": "[infra-repo] Serverless deploy design",
                "sender": "user",
                "date": "2026-11-20",
                "dense_sim": 0.9,
                "text": "Keep deploys serverless.",
            }
        ],
    )
    monkeypatch.setattr(handler.boto3, "client", lambda _svc, **kw: _FakeAWS())
    auth = _fake_sts(monkeypatch, handler, account="444455556666", arn=SLACK_BRIDGE_ARN, user_id="AROASLACK:bot")
    res = handler.lambda_handler(
        {
            "action": "ask",
            "params": {
                "question": "Should we use EC2?",
                "format": handler.ASK_FORMAT_SLACK,
                "asker": {
                    "slack_user_id": "U_BOB",
                    "slack_user_name": "Bob",
                    "slack_user_title": "Backend Engineer",
                    "channel_id": "C_ALLOW",
                    "channel_name": "dev-chat",
                    "channel_topic": "Service architecture discussions",
                    "trigger": "mention",
                },
                "thread_context": [{"speaker": "teammate", "text": "Earlier we talked about idle cost."}],
            },
            "auth": auth,
        },
        None,
    )
    assert not res.get(handler.ERROR_KEY)
    assert "*Ship it.*" in res["answer"] and "**" not in res["answer"] and "[S1]" not in res["answer"]
    assert len(res["citations"]) == 1 and len(db_calls) == 1
    prompt_text = converse_calls[0]["messages"][0]["content"][0]["text"]
    assert "Earlier we talked about idle cost." in prompt_text
    assert "Bob" in prompt_text and "#dev-chat" in prompt_text and "Service architecture discussions" in prompt_text
    tool_result_text = converse_calls[1]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert "[infra-repo] Serverless deploy design" in tool_result_text
    assert len(s3_puts) == 1 and s3_puts[0]["Bucket"] == "owner-bucket"
    saved_ask = json.loads(s3_puts[0]["Body"].decode("utf-8"))
    assert saved_ask["question"] == "Should we use EC2?"
    assert saved_ask["asker"]["slack_user_name"] == "Bob"
    assert saved_ask["answer"] == res["answer"]
    assert len(saved_ask["tool_calls"]) == 1


def _sign_slack(secret: str, ts: int, body: str) -> dict[str, str]:
    import hashlib
    import hmac

    sig = hmac.new(secret.encode(), f"v0:{ts}:{body}".encode(), hashlib.sha256).hexdigest()
    return {"X-Slack-Request-Timestamp": str(ts), "X-Slack-Signature": f"v0={sig}"}


def test_slack_bot_signature_verification_and_http_dispatch(monkeypatch):
    import time

    import slack_bot

    secret = "test-signing-secret"
    now = int(time.time())
    body = json.dumps({"type": "url_verification", "challenge": "abc-123"})
    headers = _sign_slack(secret, now, body)
    assert slack_bot.verify_slack_signature(headers, body, secret, now=now) is True
    assert slack_bot.verify_slack_signature(headers, body + "x", secret, now=now) is False
    assert slack_bot.verify_slack_signature(headers, body, secret, now=now + 400) is False

    monkeypatch.setenv("CLYNC_SLACK_SIGNING_SECRET", secret)
    monkeypatch.setenv("CLYNC_SLACK_ALLOWED_CHANNELS", "C_ALLOW")
    monkeypatch.setenv("CLYNC_SLACK_ALLOW_DM", "true")
    monkeypatch.setenv("CLYNC_SLACK_BOT_USER_ID", "U_BOT")
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "clync-share-slack-alice")
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    # Bad signature -> 401
    bad = slack_bot.lambda_handler({"headers": headers, "body": "{}"}, None)
    assert bad["statusCode"] == 401

    # url_verification -> 200 with challenge
    ok = slack_bot.lambda_handler({"headers": headers, "body": body}, None)
    assert ok["statusCode"] == 200 and json.loads(ok["body"])["challenge"] == "abc-123"

    # Authorized mention queues async invocation; retry header does not
    invoked: list[dict] = []

    class _FakeLam:
        def invoke(self, **kwargs):
            invoked.append(kwargs)
            return {}

    monkeypatch.setattr(slack_bot, "_lambda_client", lambda _r: _FakeLam())
    mention_body = json.dumps(
        {
            "type": "event_callback",
            "event": {"type": "app_mention", "user": "U_BOB", "channel": "C_ALLOW", "ts": "1.1", "text": "<@U_BOT> hi"},
        }
    )
    m_headers = _sign_slack(secret, now, mention_body)
    resp = slack_bot.lambda_handler({"headers": m_headers, "body": mention_body}, None)
    assert resp["statusCode"] == 200 and len(invoked) == 1

    retry_resp = slack_bot.lambda_handler({"headers": {**m_headers, "X-Slack-Retry-Num": "1"}, "body": mention_body}, None)
    assert retry_resp["statusCode"] == 200 and len(invoked) == 1


def test_slack_bot_channel_allowlist_dm_and_thread_followup(monkeypatch):
    import slack_bot

    allowed = {"C_ALLOW"}
    assert slack_bot._classify_event(
        {"type": "app_mention", "user": "U1", "channel": "C_ALLOW", "text": "<@UBOT> q"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "mention")
    assert slack_bot._classify_event(
        {"type": "app_mention", "user": "U1", "channel": "C_OTHER", "text": "<@UBOT> q"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) == ("refuse_channel", "mention")
    # Empty allow-list permits any channel the bot is invited to.
    assert slack_bot._classify_event(
        {"type": "app_mention", "user": "U1", "channel": "C_ANY", "text": "<@UBOT> q"},
        allowed_channels=set(), allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "mention")
    assert slack_bot._classify_event(
        {"type": "message", "user": "U1", "channel": "C_ANY", "thread_ts": "1.0", "text": "follow up"},
        allowed_channels=set(), allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "thread_reply")
    assert slack_bot._classify_event(
        {"type": "message", "channel_type": "im", "user": "U1", "channel": "D123", "text": "hello"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "dm")
    assert slack_bot._classify_event(
        {"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "follow up"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "thread_reply")
    # Duplicate message event carrying @mention in channel is ignored so app_mention handles it once.
    assert slack_bot._classify_event(
        {"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "<@UBOT> dup"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) is None
    # Unmentioned top-level message in channel is ignored.
    assert slack_bot._classify_event(
        {"type": "message", "user": "U1", "channel": "C_ALLOW", "text": "random chatter"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) is None
    # Suppression sentinel marks mention, thread follow-up, and DM as suppress without matching URLs.
    for ev, expected_trigger in (
        ({"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "human chat /no-bot"}, "thread_reply"),
        ({"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "!no-bot just checking with Bob"}, "thread_reply"),
        ({"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "了解です[no-bot]"}, "thread_reply"),
        ({"type": "app_mention", "user": "U1", "channel": "C_ALLOW", "text": "<@UBOT> fyi /nobot"}, "mention"),
        ({"type": "message", "channel_type": "im", "user": "U1", "channel": "D123", "text": "note to self /no-bot"}, "dm"),
    ):
        assert slack_bot._classify_event(ev, allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT") == (
            slack_bot.ACTION_SUPPRESS,
            expected_trigger,
        )
    assert slack_bot._classify_event(
        {"type": "message", "user": "U1", "channel": "C_ALLOW", "thread_ts": "1.0", "text": "see <https://example.com/no-bot>"},
        allowed_channels=allowed, allow_dm=True, bot_user_id="UBOT",
    ) == ("answer", "thread_reply")

    # Async thread follow-up only answers (or reacts to suppress) when the bot participated in that thread.
    api_calls: list[tuple[str, dict]] = []
    thread_root = "1700000001.000100"
    placeholder_ts = "1700000002.000500"
    monkeypatch.setenv("CLYNC_OWNER", "alice")
    monkeypatch.setattr(slack_bot, "_bot_identity", lambda: {"user_id": "UBOT", "bot_id": "BBOT"})
    monkeypatch.setattr(
        slack_bot,
        "_slack_api",
        lambda m, p, **kw: api_calls.append((m, p)) or {"ok": True, "ts": placeholder_ts},
    )
    monkeypatch.setattr(
        slack_bot,
        "_slack_get",
        lambda _m, p, **kw: {"ok": True, "messages": [{"ts": thread_root, "user": "U1", "text": "other thread"}]},
    )
    slack_bot._process_async_event(
        {
            "action": "answer",
            "trigger": "thread_reply",
            "event": {"type": "message", "user": "U2", "channel": "C_ALLOW", "ts": "1700000002.000100", "thread_ts": thread_root, "text": "ping"},
        }
    )
    slack_bot._process_async_event(
        {
            "action": slack_bot.ACTION_SUPPRESS,
            "trigger": "thread_reply",
            "event": {"type": "message", "user": "U2", "channel": "C_ALLOW", "ts": "1700000002.000200", "thread_ts": thread_root, "text": "human chat /no-bot"},
        }
    )
    assert api_calls == []

    # Suppressed DM leaves a thumbs-up reaction and sends no reply.
    slack_bot._process_async_event(
        {
            "action": slack_bot.ACTION_SUPPRESS,
            "trigger": "dm",
            "event": {"type": "message", "channel_type": "im", "user": "U2", "channel": "D999", "ts": "1700000002.000300", "text": "note /no-bot"},
        }
    )
    assert api_calls == [
        ("reactions.add", {"channel": "D999", "timestamp": "1700000002.000300", "name": slack_bot.SUPPRESS_REACTION})
    ]
    api_calls.clear()

    # Now bot did participate -> posts placeholder in thread, asks with context, then updates placeholder in place.
    asked: list[tuple[str, list]] = []
    monkeypatch.setattr(
        slack_bot,
        "_lookup_user_info",
        lambda uid: {"name": "Bob", "title": "Infra Eng"},
    )
    monkeypatch.setattr(
        slack_bot,
        "_lookup_channel_info",
        lambda cid, *, is_dm: {} if is_dm else {"channel_name": "eng-dev", "channel_topic": "Platform decisions"},
    )
    monkeypatch.setattr(
        slack_bot,
        "_slack_get",
        lambda _m, p, **kw: {
            "ok": True,
            "messages": [
                {"ts": thread_root, "user": "U1", "text": "<@UBOT> use lambda?"},
                {"ts": "1700000001.000200", "user": "UBOT", "bot_id": "BBOT", "text": "Yes, serverless."},
                {"ts": "1700000002.000100", "user": "U1", "text": "what about cold starts?"},
            ],
        },
    )
    monkeypatch.setattr(
        slack_bot,
        "_ask_share",
        lambda q, ctx, **kw: asked.append((q, ctx, kw.get("asker"))) or {"answer": "Keep container slim.", "citations": []},
    )
    slack_bot._process_async_event(
        {
            "action": "answer",
            "trigger": "thread_reply",
            "event": {"type": "message", "user": "U1", "channel": "C_ALLOW", "ts": "1700000002.000100", "thread_ts": thread_root, "text": "what about cold starts?"},
        }
    )
    assert asked[0][0] == "what about cold starts?" and len(asked[0][1]) == 2
    assert asked[0][2]["slack_user_name"] == "Bob" and asked[0][2]["slack_user_title"] == "Infra Eng"
    assert asked[0][2]["channel_name"] == "eng-dev" and asked[0][2]["channel_topic"] == "Platform decisions"
    posted_in_thread = [p for _, p in api_calls if p.get("thread_ts") == thread_root]
    assert len(posted_in_thread) == 1 and "Alice" in posted_in_thread[0]["text"]
    updated = [p for _, p in api_calls if p.get("ts") == placeholder_ts]
    assert len(updated) == 1 and updated[0]["channel"] == "C_ALLOW" and updated[0]["text"] == "Keep container slim."
    assert updated[0]["blocks"]

    # Block Kit builder puts grounding line first in a context block and renders CJK *bold* + bullets natively.
    ja_answer = (
        "_外挿 · Aliceのv2設計での判断から（v3自体の直接の判断なし）_\n\n"
        "まず、*初回応答の待ち時間を短くすること*と、`v3` の分離を優先してください。\n\n"
        "• *共有フリート:* 同時実行の上限を決める\n"
        "• *専用フリート:* 5分リンガー"
    )
    blocks = slack_bot.build_slack_blocks(ja_answer)
    assert len(blocks) == 2
    assert "外挿" in blocks[0]["elements"][0]["text"]
    rt_elems = blocks[1]["elements"]
    para_runs = rt_elems[0]["elements"]
    assert any(r["text"] == "初回応答の待ち時間を短くすること" and r.get("style", {}).get("bold") for r in para_runs)
    assert any(r["text"] == "v3" and r.get("style", {}).get("code") for r in para_runs)
    assert all("*" not in r["text"] for r in para_runs)
    assert len(rt_elems[1]["elements"]) == 2

    # Japanese question posts a Japanese placeholder, distinct from English/Chinese/Korean.
    langs = {
        slack_bot.detect_lang("Should we use Lambda?"),
        slack_bot.detect_lang("Lambdaを使うべきですか？"),
        slack_bot.detect_lang("我们应该用 Lambda 吗？"),
        slack_bot.detect_lang("람다를 사용해야 할까요?"),
    }
    assert len(langs) == 4
    api_calls.clear()
    slack_bot._process_async_event(
        {
            "action": "answer",
            "trigger": "mention",
            "event": {"type": "app_mention", "user": "U1", "channel": "C_ALLOW", "ts": "1700000003.000100", "text": "<@UBOT> サーバーレスの方針は？"},
        }
    )
    ja_ph = [p["text"] for _, p in api_calls if p.get("thread_ts") == "1700000003.000100"][0]
    assert "Alice" in ja_ph and ja_ph != posted_in_thread[0]["text"] and any("぀" <= ch <= "ヿ" for ch in ja_ph)

    # Top-level DM follow-up pulls recent chronological DM history (skipping stale turns) as context.
    asked.clear()
    monkeypatch.setattr(
        slack_bot,
        "_slack_get",
        lambda method, p, **kw: {
            "ok": True,
            "messages": [
                {"ts": "1700005010.000100", "user": "UBOT", "bot_id": "BBOT", "text": "Use serverless Lambda."},
                {"ts": "1700005000.000100", "user": "U1", "text": "Lambda or EC2?"},
                {"ts": "1699900000.000100", "user": "U1", "text": "ancient message from yesterday"},
            ],
        },
    )
    slack_bot._process_async_event(
        {
            "action": "answer",
            "trigger": "dm",
            "event": {"type": "message", "channel_type": "im", "user": "U1", "channel": "D999", "ts": "1700005020.000100", "text": "say that in Chinese"},
        }
    )
    assert [t["text"] for t in asked[0][1]] == ["Lambda or EC2?", "Use serverless Lambda."]


def test_ask_uses_owner_persona_for_extrapolation_when_archive_hits_empty(monkeypatch, handler):
    import clync_cipher

    captured: dict = {}
    monkeypatch.setattr(handler, "_hybrid_search", lambda *_a, **_kw: [])
    monkeypatch.setattr(handler, "_assert_bedrock_logging_off", lambda: None)
    monkeypatch.setattr(handler, "_record_ask", lambda *_a, **_kw: ("ask1", "asks/2026/12/01/ask1.json"))
    monkeypatch.setattr(
        handler,
        "_load_persona",
        lambda: {"stance_principles": "Prefer reversible steps.", "voice_guide": "Short and dry."},
    )

    class _FakeBedrock:
        def converse(self, **kw):
            captured["system"] = kw["system"][0]["text"]
            captured["user"] = kw["messages"][0]["content"][0]["text"]
            return {
                "output": {
                    "message": {
                        "content": [
                            {
                                "text": "_Extrapolated · No related past traces; inferred from Alice's general style & principles_\n\nNo past traces on this, but Alice would likely pick whichever is easier to reverse."
                            }
                        ]
                    }
                }
            }

    monkeypatch.setattr(handler.boto3, "client", lambda *_a, **_kw: _FakeBedrock())
    res = handler._handle_ask(
        cipher=clync_cipher.ClyncCipher(b"\x02" * 32),
        caller={"arn": "arn:aws:sts::111122223333:assumed-role/slack/bot", "is_slack": True},
        params={"question": "tabs or spaces?", "format": "slack"},
    )
    assert "Prefer reversible steps." in captured["system"]
    assert "Short and dry." in captured["system"]
    assert "Banter" not in captured["system"]
    assert "easier to reverse" in res["answer"]


def test_ask_tool_loop_uses_recent_activity_read_episode_noise_filter_and_cap(monkeypatch, handler):
    import clync_cipher

    cipher = clync_cipher.ClyncCipher(b"\x03" * 32)
    monkeypatch.setattr(handler, "_assert_bedrock_logging_off", lambda: None)
    monkeypatch.setattr(handler, "_load_persona", lambda: {})
    recorded: list[dict] = []
    monkeypatch.setattr(
        handler,
        "_record_ask",
        lambda _caller, **kw: (recorded.append(kw), ("ask-loop", "asks/2026/12/01/ask-loop.json"))[1],
    )
    db_calls: list[tuple[str, dict]] = []

    def fake_db(op, **args):
        db_calls.append((op, args))
        if op == store.recent_chunks.__name__:
            chunks = [
                ("c-noise-1", "u1", 1, "claude_code", "[proj-a] Session A", "user", "[proj-a] Session A | user: /take-it-away", "2026-12-01"),
                ("c-noise-2", "u1", 2, "claude_code", "[proj-a] Session A", "user", "[proj-a] Session A: continue", "2026-12-01"),
                ("c-real", "u1", 5, "claude_code", "[proj-a] Migration policy", "user",
                 "[proj-a] Migration policy: Keep schema migrations out of app code and gate rollout on QA p95.", "2026-12-01"),
            ]
            return [
                {
                    "chunk_id": cid,
                    "unit_id": uid,
                    "msg_idx": midx,
                    "chunk_idx": 0,
                    "date": dt,
                    "payload_ct": cipher.encrypt_text(
                        json.dumps({"source": src, "unit_name": uname, "sender": snd, "lang": "en", "text": txt}),
                        aad=f"chunks:{cid}",
                    ),
                }
                for cid, uid, midx, src, uname, snd, txt, dt in chunks
            ]
        if op == store.messages.__name__:
            return {
                "rows": [
                    {
                        "msg_idx": 4,
                        "payload_ct": cipher.encrypt_text(
                            json.dumps({"sender": "assistant", "text": "Should migrations run at app startup?"}),
                            aad="messages:u1:4",
                        ),
                    },
                    {
                        "msg_idx": 5,
                        "payload_ct": cipher.encrypt_text(
                            json.dumps({"sender": "user", "text": "No, keep schema migrations out of app code."}),
                            aad="messages:u1:5",
                        ),
                    },
                ],
                "next_idx": None,
            }
        if op == store.answering.__name__:
            return [[]]
        return {}

    monkeypatch.setattr(handler, "_db", fake_db)
    monkeypatch.setattr(
        handler,
        "_hybrid_search",
        lambda *_a, **_kw: [
            {
                "chunk_id": "c-weak",
                "unit_id": "u2",
                "msg_idx": 0,
                "source": "claude_code",
                "unit_name": "[other] Weak",
                "sender": "user",
                "date": "2026-11-01",
                "dense_sim": 0.25,
                "text": "Unrelated low similarity snippet.",
            }
        ],
    )

    converse_calls: list[dict] = []

    class _FakeBedrock:
        def converse(self, **kw):
            converse_calls.append(json.loads(json.dumps(kw)))
            turn = len(converse_calls)
            if turn == 1:
                return {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "content": [
                                {"toolUse": {"toolUseId": "t1", "name": handler.TOOL_RECENT, "input": {"days": 14}}},
                                {"toolUse": {"toolUseId": "t2", "name": handler.TOOL_SEARCH, "input": {"query": "migrations"}}},
                            ]
                        }
                    },
                }
            if turn == 2:
                return {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "content": [
                                {"toolUse": {"toolUseId": "t3", "name": handler.TOOL_READ_EPISODE, "input": {"slot": "S1", "radius": 2}}},
                            ]
                        }
                    },
                }
            return {
                "stopReason": "end_turn",
                "output": {
                    "message": {
                        "content": [
                            {"text": "_Direct · Based on Alice's recent work on proj-a_\n\nIn proj-a, Alice wants schema migrations kept out of app code [S1]."}
                        ]
                    }
                },
            }

    monkeypatch.setattr(handler.boto3, "client", lambda *_a, **_kw: _FakeBedrock())
    res = handler._handle_ask(
        cipher=cipher,
        caller={"arn": "arn:aws:sts::111122223333:assumed-role/slack/bot", "is_slack": True},
        params={"question": "What are Alice's recent concerns?", "format": "slack"},
    )
    assert len(converse_calls) == 3
    # Turn 2 received filtered recent_activity (no /take-it-away or bare 'continue') and empty weak search_history.
    t1_results = converse_calls[1]["messages"][-1]["content"]
    recent_out = t1_results[0]["toolResult"]["content"][0]["text"]
    search_out = t1_results[1]["toolResult"]["content"][0]["text"]
    assert "[S1]" in recent_out and "Migration policy" in recent_out
    assert "/take-it-away" not in recent_out and "Session A: continue" not in recent_out
    assert "c-weak" not in search_out and "Unrelated low similarity" not in search_out
    # Turn 3 received read_episode surrounding turns.
    ep_out = converse_calls[2]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert "Should migrations run at app startup?" in ep_out
    assert "[S1]" not in res["answer"]
    assert len(res["citations"]) == 1
    assert recorded[0]["tool_calls"][0]["tool"] == handler.TOOL_RECENT
    assert recorded[0]["tool_calls"][2]["tool"] == handler.TOOL_READ_EPISODE


def test_ask_tool_loop_enforces_round_cap_and_synthesizes_final_answer(monkeypatch, handler):
    import clync_cipher

    cipher = clync_cipher.ClyncCipher(b"\x04" * 32)
    monkeypatch.setattr(handler, "_assert_bedrock_logging_off", lambda: None)
    monkeypatch.setattr(handler, "_load_persona", lambda: {})
    monkeypatch.setattr(handler, "_record_ask", lambda *_a, **_kw: ("ask-cap", "asks/2026/12/01/ask-cap.json"))
    monkeypatch.setattr(handler, "_db", lambda op, **kw: {} if op == store.insert_citations.__name__ else [])
    monkeypatch.setattr(handler, "_answering", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        handler,
        "_hybrid_search",
        lambda *_a, **_kw: [
            {
                "chunk_id": "c1",
                "unit_id": "u1",
                "msg_idx": 0,
                "source": "claude_code",
                "unit_name": "[repo] Caching",
                "sender": "user",
                "date": "2026-11-30",
                "dense_sim": 0.85,
                "text": "Prefer simple TTL cache.",
            }
        ],
    )

    calls = 0

    class _RunawayBedrock:
        def converse(self, **kw):
            nonlocal calls
            calls += 1
            if "toolConfig" in kw:
                return {
                    "stopReason": "tool_use",
                    "output": {
                        "message": {
                            "content": [
                                {"toolUse": {"toolUseId": f"t{calls}", "name": handler.TOOL_SEARCH, "input": {"query": f"q{calls}"}}}
                            ]
                        }
                    },
                }
            return {
                "stopReason": "end_turn",
                "output": {"message": {"content": [{"text": "Alice prefers a simple TTL cache [S1]."}]}},
            }

    monkeypatch.setattr(handler.boto3, "client", lambda *_a, **_kw: _RunawayBedrock())
    res = handler._handle_ask(
        cipher=cipher,
        caller={"arn": "arn:aws:sts::111122223333:assumed-role/Team/bob", "is_slack": False},
        params={"question": "How should we cache?"},
    )
    # 3 tool rounds + 1 finalize turn with toolConfig + 1 tool-free fallback when model still emits toolUse.
    assert calls == handler.ASK_MAX_TOOL_ROUNDS + 2
    assert "TTL cache" in res["answer"]
    assert len(res["citations"]) == 1


def test_slack_bot_fetches_slack_and_github_links_with_access_boundaries_and_app_jwt(monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    import slack_bot

    # Extract Slack + GitHub links deduplicated and capped.
    msg = (
        "Check <https://work.slack.com/archives/C0PUB111/p1700000001000200?thread_ts=1700000000.000100|thread> "
        "and <https://github.com/org-a/app/pull/42> and https://github.com/org-a/app/issues/7 "
        "and https://github.com/org-a/app/commit/abcdef1"
    )
    links = slack_bot._extract_links(msg)
    assert len(links) == slack_bot.MAX_LINKED_ITEMS
    assert [ln["kind"] for ln in links] == ["slack", "github", "github"]

    # Slack access boundaries: public joined ok, private in another channel blocked, private in DM requires membership.
    slack_routes = {
        "conversations.info": lambda p: {
            "C0PUB111": {"ok": True, "channel": {"id": "C0PUB111", "name": "eng", "is_private": False, "is_member": True}},
            "C0PRIV22": {"ok": True, "channel": {"id": "C0PRIV22", "name": "secret", "is_private": True, "is_member": True}},
        }.get(p.get("channel"), {"ok": True, "channel": {"id": "C0OUT333", "name": "unjoined", "is_private": False, "is_member": False}}),
        "conversations.members": lambda _p: {"ok": True, "members": ["U_MEMBER"], "response_metadata": {}},
        "conversations.replies": lambda _p: {"ok": True, "messages": [{"ts": "1700000000.000100", "user": "U1", "text": "Deploy Lambda first."}]},
        "users.info": lambda _p: {"ok": True, "user": {"profile": {"display_name": "Carol"}}},
    }
    monkeypatch.setattr(slack_bot, "_slack_get", lambda method, params, **_kw: slack_routes[method](params))
    pub_res = slack_bot._fetch_slack_link(
        {"kind": "slack", "channel": "C0PUB111", "ts": "1700000001.000200", "thread_ts": "1700000000.000100", "url": "https://w.slack.com/archives/C0PUB111/p1700000001000200"},
        source_channel="C0OTHER4", asker_user_id="U_OUTSIDER", trigger="mention",
    )
    assert pub_res["status"] == slack_bot.LINK_STATUS_OK
    assert "Deploy Lambda first." in pub_res["content"] and "Carol" in pub_res["content"]

    priv_in_chan = slack_bot._fetch_slack_link(
        {"kind": "slack", "channel": "C0PRIV22", "ts": "1700000001.000200", "thread_ts": "", "url": "https://w.slack.com/archives/C0PRIV22/p1700000001000200"},
        source_channel="C0PUB111", asker_user_id="U_MEMBER", trigger="mention",
    )
    assert priv_in_chan["status"] != slack_bot.LINK_STATUS_OK

    priv_dm_nonmember = slack_bot._fetch_slack_link(
        {"kind": "slack", "channel": "C0PRIV22", "ts": "1700000001.000200", "thread_ts": "", "url": "https://w.slack.com/archives/C0PRIV22/p1700000001000200"},
        source_channel="D0DM5555", asker_user_id="U_OUTSIDER", trigger="dm",
    )
    assert priv_dm_nonmember["status"] != slack_bot.LINK_STATUS_OK

    priv_dm_member = slack_bot._fetch_slack_link(
        {"kind": "slack", "channel": "C0PRIV22", "ts": "1700000001.000200", "thread_ts": "1700000000.000100", "url": "https://w.slack.com/archives/C0PRIV22/p1700000001000200"},
        source_channel="D0DM5555", asker_user_id="U_MEMBER", trigger="dm",
    )
    assert priv_dm_member["status"] == slack_bot.LINK_STATUS_OK and "Deploy Lambda first." in priv_dm_member["content"]

    # GitHub App RS256 JWT + installation token exchange + owner allowlist + PR fetch.
    priv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    monkeypatch.setenv("CLYNC_GITHUB_APP_ID", "12345")
    monkeypatch.setenv("CLYNC_GITHUB_PRIVATE_KEY_PEM", pem)
    monkeypatch.setenv("CLYNC_GITHUB_ALLOWED_OWNERS", "org-a")
    monkeypatch.setattr(slack_bot, "_GH_PEM_CACHE", None)
    monkeypatch.setattr(slack_bot, "_GH_INSTALL_IDS", {})
    monkeypatch.setattr(slack_bot, "_GH_INSTALL_TOKENS", {})

    gh_routes = {
        "/orgs/org-a/installation": {"id": 999},
        "/app/installations/999/access_tokens": {"token": "ghs_test_token", "expires_at": "2099-01-01T00:00:00Z"},
        "/repos/org-a/app/pulls/42": {"title": "Remove silent fallback", "state": "open", "user": {"login": "bob"}, "base": {"ref": "main"}, "head": {"ref": "fix"}, "body": "Fail loud on missing config."},
        "/repos/org-a/app/pulls/42/files?per_page=25": [{"filename": "app.py", "status": "modified", "additions": 3, "deletions": 1, "patch": "@@ -1 +1 @@\n+raise ValueError('missing')"}],
        "/repos/org-a/app/issues/42/comments?per_page=15": [],
    }
    monkeypatch.setattr(slack_bot, "_github_request", lambda _m, path, *, token=None: gh_routes[path])
    pr_item = slack_bot._fetch_github_link(
        {"kind": "github", "owner": "org-a", "repo": "app", "subkind": "pull", "rest": "42", "url": "https://github.com/org-a/app/pull/42"}
    )
    assert pr_item["status"] == slack_bot.LINK_STATUS_OK
    assert "Remove silent fallback" in pr_item["content"] and "raise ValueError('missing')" in pr_item["content"]
    # Unlisted org must not receive org-a's installation token.
    assert slack_bot._github_installation_token("other-org") is None


    # Follow-up messages without a URL still pick up links from recent prior teammate turns.
    monkeypatch.setattr(slack_bot, "_fetch_slack_link", lambda ln, **_kw: {"kind": "slack", "url": ln["url"], "title": "#eng", "status": slack_bot.LINK_STATUS_OK, "content": "hi"})
    followup_links = slack_bot._collect_linked_context(
        "try again",
        source_channel="D0DM5555",
        asker_user_id="U_MEMBER",
        trigger="dm",
        thread_context=[
            {"speaker": "teammate", "text": "check https://w.slack.com/archives/C0PUB111/p1700000001000200"},
            {"speaker": "Alice Bot", "text": "couldn't open it earlier"},
        ],
    )
    assert len(followup_links) == 1 and followup_links[0]["status"] == slack_bot.LINK_STATUS_OK


def test_handler_attaches_external_context_and_logs_only_metadata(monkeypatch, handler):
    import clync_cipher

    cipher = clync_cipher.ClyncCipher(b"\x05" * 32)
    monkeypatch.setattr(handler, "_assert_bedrock_logging_off", lambda: None)
    monkeypatch.setattr(handler, "_load_persona", lambda: {})
    monkeypatch.setattr(handler, "_db", lambda *_a, **_kw: {})
    captured: dict = {}
    s3_puts: list[dict] = []

    class _FakeAWS:
        def converse(self, **kw):
            captured.update(kw)
            return {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "Fail loud instead of swallowing."}]}}}

        def put_object(self, **kw):
            s3_puts.append(kw)
            return {}

    monkeypatch.setattr(handler, "STAGING_BUCKET", "owner-bucket")
    monkeypatch.setattr(handler.boto3, "client", lambda *_a, **_kw: _FakeAWS())
    handler._handle_ask(
        cipher=cipher,
        caller={"arn": "arn:aws:sts::111122223333:assumed-role/Team/bob", "is_slack": False},
        params={
            "question": "What would Alice say to this PR?",
            "context": "PR #42 diff: except Exception: return None",
            "linked_context": [
                {"kind": "github", "url": "https://github.com/org/repo/pull/42", "title": "org/repo#42", "status": "ok", "content": "patch body"},
                {"kind": "slack", "url": "https://w.slack.com/archives/C1/p1", "title": "#priv", "status": "inaccessible", "content": "restricted room"},
            ],
        },
    )
    user_msg = captured["messages"][0]["content"][0]["text"]
    assert "except Exception: return None" in user_msg
    assert "org/repo#42" in user_msg and "restricted room" in user_msg
    saved = json.loads(s3_puts[0]["Body"].decode("utf-8"))
    assert len(saved["external_links"]) == 2 and "patch body" not in json.dumps(saved)


def test_list_owner_asks_reads_newest_first_and_filters_by_since_and_surface(tmp_path, monkeypatch):
    import deploy

    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    deploy._save_state(
        "alice",
        {"account_id": "444455556666", "region": "us-east-1", "staging_bucket": "owner-bucket"},
    )
    stored = {
        "asks/2026/11/28/20261128T010000000000Z-aaa.json": {
            "id": "aaa",
            "asked_at": "2026-11-28T01:00:00+00:00",
            "surface": "mcp",
            "asker": {"caller_arn": "arn:aws:sts::111122223333:assumed-role/PU/carol"},
            "question": "Old MCP question",
            "answer": "Old answer",
            "citations": [],
        },
        "asks/2026/11/30/20261130T050000000000Z-bbb.json": {
            "id": "bbb",
            "asked_at": "2026-11-30T05:00:00+00:00",
            "surface": "slack",
            "asker": {"slack_user_name": "Bob", "channel_id": "C1", "trigger": "mention"},
            "question": "New Slack question",
            "answer": "New answer",
            "citations": [{"handle": "clync-alice-1234"}],
        },
    }

    class _FakeS3:
        def get_paginator(self, _name):
            class _Pag:
                def paginate(self, **_kw):
                    return [{"Contents": [{"Key": k} for k in sorted(stored)]}]

            return _Pag()

        def get_object(self, *, Bucket, Key):
            body = json.dumps(stored[Key]).encode("utf-8")
            return {"Body": type("B", (), {"read": staticmethod(lambda: body)})()}

    class _FakeSession:
        def __init__(self, **_kw):
            pass

        def client(self, _name):
            return _FakeS3()

    monkeypatch.setattr(deploy.boto3, "Session", _FakeSession)
    all_recs = deploy.list_owner_asks(None, limit=10)
    assert [r["id"] for r in all_recs] == ["bbb", "aaa"]

    recent_slack = deploy.list_owner_asks("alice", since="2026-11-29", surface="slack")
    assert [r["id"] for r in recent_slack] == ["bbb"]
    formatted = deploy.format_asks(recent_slack, full=True)
    assert "Bob" in formatted and "New Slack question" in formatted and "clync-alice-1234" in formatted


def test_slack_trace_o1_index_fallback_and_citation_resolution(tmp_path, monkeypatch, handler):
    import deploy

    # Permalink parsing handles reply URLs with query strings and CHANNEL:TS shorthand.
    assert deploy.parse_slack_target(
        "https://example.slack.com/archives/C12345/p1796090869316259?thread_ts=1796090866.465899&cid=C12345"
    ) == ("C12345", "1796090869.316259", "1796090866.465899")
    assert deploy.parse_slack_target("D99999:1796056865.199209") == ("D99999", "1796056865.199209", "")

    # _record_ask writes the ask log plus O(1) reverse pointers for both reply_ts and question_ts.
    objects: dict[str, bytes] = {}

    class _MemS3:
        def put_object(self, *, Bucket, Key, Body, **_kw):
            objects[Key] = Body
            return {}

        def get_object(self, *, Bucket, Key):
            if Key not in objects:
                raise handler.ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            data = objects[Key]
            return {"Body": type("B", (), {"read": staticmethod(lambda: data)})()}

        def get_paginator(self, _name):
            class _Pag:
                def paginate(self, *, Bucket, Prefix):
                    matched = [{"Key": k} for k in sorted(objects) if k.startswith(Prefix)]
                    return [{"Contents": matched}]

            return _Pag()

    mem_s3 = _MemS3()
    monkeypatch.setattr(handler, "STAGING_BUCKET", "owner-bucket")
    monkeypatch.setattr(handler.boto3, "client", lambda *_a, **_kw: mem_s3)
    import time

    base_sec = int(time.time())
    q_ts = f"{base_sec - 3}.465899"
    r_ts = f"{base_sec}.316259"
    link_ts = f"{base_sec + 1}.000100"
    r_p = r_ts.replace(".", "")
    permalink = f"https://example.slack.com/archives/C12345/p{r_p}?thread_ts={q_ts}"

    ask_id, ask_key = handler._record_ask(
        {"arn": "arn:aws:sts::444455556666:assumed-role/clync-share-slack-alice-role/bot"},
        question="Why serverless?",
        answer="Lower idle cost.",
        citations=[{"handle": "clync-alice-abc123", "source_type": "claude_code", "provenance": "alice", "date": "2026-11-30"}],
        surface="slack",
        asker_meta={
            "slack_user_id": "U1",
            "slack_user_name": "Bob",
            "channel_id": "C12345",
            "trigger": "mention",
            "thread_ts": q_ts,
            "question_ts": q_ts,
            "reply_ts": r_ts,
        },
        thread_turns=[],
        persona_used=True,
        retrieved_slots=[{"slot": "S1", "source": "claude_code", "unit_id": "u1", "msg_idx": 4, "unit_name": "arch", "sender": "user", "date": "2026-11-30", "dense_sim": 0.91, "cited": True, "handle": "clync-alice-abc123"}],
    )
    # Fallback reply_ts linking works and rejects path traversal.
    handler._handle_link_slack_reply(
        {"ask_key": ask_key, "ask_id": ask_id, "channel_id": "C12345", "reply_ts": link_ts}
    )
    with pytest.raises(ValueError):
        handler._handle_link_slack_reply(
            {"ask_key": "../secret.json", "ask_id": ask_id, "channel_id": "C12345", "reply_ts": link_ts}
        )

    # trace_slack_link resolves O(1) via by-slack index + invokes resolve_citation, and list_owner_asks ignores index pointers.
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    deploy._save_state(
        "alice",
        {
            "account_id": "444455556666",
            "region": "us-east-1",
            "staging_bucket": "owner-bucket",
            "lambda_arn": "arn:aws:lambda:us-east-1:444455556666:function:clync-share-alice",
        },
    )

    class _FakeSession:
        def __init__(self, **_kw):
            pass

        def client(self, _name):
            return mem_s3

    monkeypatch.setattr(deploy.boto3, "Session", _FakeSession)
    monkeypatch.setattr(
        deploy.share_client,
        "invoke_share_lambda",
        lambda arn, action, params, **_kw: {"handle": params["handle"], "text": "Resolved transcript excerpt"},
    )
    assert len(deploy.list_owner_asks("alice", limit=10)) == 1
    traced = deploy.trace_slack_link(permalink, owner="alice")
    assert traced["record"]["id"] == ask_id
    assert traced["record"]["persona_used"] is True
    assert traced["resolved_citations"][0]["text"] == "Resolved transcript excerpt"
    link_permalink = f"https://example.slack.com/archives/C12345/p{link_ts.replace('.', '')}"
    assert deploy.trace_slack_link(link_permalink, owner="alice", resolve_citations=False)["record"]["id"] == ask_id

    # Deleting the by-slack pointers exercises the pre-index date-scan fallback.
    index_keys = [k for k in objects if k.startswith(f"{handler.SLACK_INDEX_PREFIX}/")]
    assert len(index_keys) == 3
    for k in index_keys:
        del objects[k]
    fallback = deploy.trace_slack_link(permalink, owner="alice", resolve_citations=False)
    assert fallback["record"]["id"] == ask_id
    assert fallback["resolved_citations"] == []


def test_voice_markdown_roundtrip_and_build_only_sends_in_scope_material(tmp_path, monkeypatch):
    import deploy
    import dream

    md = deploy.render_persona_markdown(
        {"stance_principles": "- Verify before merging.", "voice_guide": "- Plain paragraphs."}
    )
    parsed = deploy.parse_persona_markdown(md)
    assert parsed == {"stance_principles": "- Verify before merging.", "voice_guide": "- Plain paragraphs."}
    with pytest.raises(ValueError):
        deploy.parse_persona_markdown("no section headers here")

    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    deploy._write_private_json(deploy._scope_path("alice"), {"origins": ["claude_code"], "path_prefixes": ["/work"]})

    class _DummyCon:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(deploy.clync, "connect_pg", lambda: _DummyCon())
    monkeypatch.setattr(
        deploy,
        "_collect_in_scope_voice_corpus",
        lambda _con, _scope: (["Prefer small reversible deploys."], ["[claude_code] Keep tests sharp."]),
    )
    samples = tmp_path / "samples.md"
    samples.write_text("Hey team, pushing the parser fix after lunch.", encoding="utf-8")

    worker_calls: list[dict] = []

    def _fake_worker(prompt, schema, *, system, model):
        worker_calls.append({"prompt": prompt, "system": system, "model": model})
        return {"stance_principles": "- Small reversible deploys.", "voice_guide": "- Brief teammate updates."}, {"total_cost_usd": 0.01}

    monkeypatch.setattr(dream, "_run_worker", _fake_worker)
    built = deploy.build_persona("alice", samples_file=str(samples), model="sonnet")
    assert "Prefer small reversible deploys." in worker_calls[0]["prompt"]
    assert "pushing the parser fix after lunch." in worker_calls[0]["prompt"]
    assert built["stance_principles"] == "- Small reversible deploys."
    assert deploy._local_persona_path("alice").exists()


def test_bot_avatar_crops_nonsquare_input_and_renders_framed_square_png(tmp_path):
    import shutil
    import struct
    import zlib

    import bot_avatar

    if not shutil.which("rsvg-convert"):
        pytest.skip("rsvg-convert not installed")

    def _solid_png(w: int, h: int, rgb: tuple[int, int, int]) -> bytes:
        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )

    src = tmp_path / "portrait.png"
    src.write_bytes(_solid_png(30, 20, (240, 180, 20)))
    out = tmp_path / "framed.png"
    bot_avatar.render_bot_avatar(src, out, size=512)
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (512, 512)
    assert len(data) > 4000




def test_handler_reads_a_long_conversation_through_the_proxy_in_pages(owner_schema, monkeypatch, handler):
    con = owner_schema
    cipher = ClyncCipher(_key(9), dense_dim=DIM_D, sparse_dim=DIM_S)
    uid = "u-long"
    meta_ct = cipher.encrypt_text(json.dumps({"title": "Long", "source": "claude_code"}), aad=f"units:{uid}")
    recs = [{"t": "unit", "unit_id": uid, "source_hmac": "src", "kind_hmac": "k", "meta_ct": meta_ct}]
    for i in range(5):
        payload = json.dumps({"sender": "user", "text": f"message number {i} " + "pad " * 50})
        recs.append(
            {
                "t": "msg",
                "unit_id": uid,
                "msg_idx": i,
                "sender_hmac": cipher.hmac_facet("sender", "user"),
                "payload_ct": cipher.encrypt_text(payload, aad=f"messages:{uid}:{i}"),
            }
        )
    store.ingest(
        con,
        batches=[[json.dumps(r) for r in recs]],
        dense_dim=DIM_D,
        sparse_dim=DIM_S,
        ensure_hnsw_after=False,
        drop_hnsw_first=False,
    )

    # Each ciphertext is a few hundred bytes, so this budget forces one message per page.
    monkeypatch.setattr(store, "PAGE_MAX_BYTES", 600)
    pages = []

    def via_proxy(op, **args):
        out = json.loads(json.dumps(dbproxy.resolve_op(op)(con, **args)))
        if op == store.messages.__name__:
            pages.append(out)
        return out

    monkeypatch.setattr(handler, "_db", via_proxy)
    monkeypatch.setattr(handler, "_get_cipher", lambda: cipher)
    monkeypatch.setattr(
        handler,
        "_verify_caller",
        lambda _a: {
            "account": "444455556666",
            "arn": "arn:aws:sts::444455556666:assumed-role/Admin/alice",
            "user_id": "AROAOWNER:alice",
            "is_owner": True,
            "is_push": False,
        },
    )
    res = handler.lambda_handler({"action": "get_conversation", "auth": {}, "params": {"uuid": uid}}, None)
    assert len(pages) > 1
    positions = [res["text"].index(f"message number {i} ") for i in range(5)]
    assert positions == sorted(positions)


def test_handshake_says_never_pushed_before_any_ingest_and_gives_the_ingest_time_after_one(owner_schema, monkeypatch, handler):
    con = owner_schema
    monkeypatch.setattr(
        handler, "_db", lambda op, **args: json.loads(json.dumps(dbproxy.resolve_op(op)(con, **args)))
    )
    monkeypatch.setattr(
        handler,
        "_verify_caller",
        lambda _a: {"account": "111122223333", "arn": "arn:aws:sts::111122223333:assumed-role/TeamPU/bob",
                    "user_id": "AROAPU:bob", "is_owner": False, "is_push": False},
    )
    assert handler.lambda_handler({"action": "handshake", "auth": {}}, None)["last_push_at"] is None

    started = datetime.now(timezone.utc)
    store.ingest(
        con, batches=[_ndjson_batch()], dense_dim=DIM_D, sparse_dim=DIM_S, ensure_hnsw_after=False, drop_hnsw_first=False
    )
    finished = datetime.now(timezone.utc)

    pushed_at = datetime.fromisoformat(handler.lambda_handler({"action": "handshake", "auth": {}}, None)["last_push_at"])
    assert started <= pushed_at <= finished


def test_push_delta_watermark_skips_unchanged_and_honors_full():
    import deploy

    t1 = datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 21, 10, 0, tzinfo=timezone.utc)
    units = [
        {"unit_id": "u-same", "updated_at": t1},
        {"unit_id": "u-updated", "updated_at": t2},
        {"unit_id": "u-new", "updated_at": t2},
    ]
    watermark = {"u-same": t1.isoformat(), "u-updated": t1.isoformat()}
    delta = deploy._filter_changed_units(units, watermark, full=False)
    assert [u["unit_id"] for u in delta] == ["u-updated", "u-new"]
    assert [u["unit_id"] for u in deploy._filter_changed_units(units, watermark, full=True)] == [
        "u-same",
        "u-updated",
        "u-new",
    ]


def test_connect_auto_detects_aws_profile_by_account_and_prefers_poweruser(tmp_path, monkeypatch):
    monkeypatch.setenv("CLYNC_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    aws_cfg = tmp_path / "aws_config"
    aws_cfg.write_text(
        "[profile other-acct]\n"
        "sso_account_id = 999988887777\n"
        "sso_role_name = AWSPowerUserAccess\n\n"
        "[profile team-ro]\n"
        "sso_account_id = 111122223333\n"
        "sso_role_name = ReadOnlyAccess\n\n"
        "[profile team-admin]\n"
        "sso_account_id = 111122223333\n"
        "sso_role_name = AWSAdministratorAccess\n\n"
        "[profile team-pu]\n"
        "sso_account_id = 111122223333\n"
        "sso_role_name = AWSPowerUserAccess\n\n"
        "[profile assumed-role]\n"
        "role_arn = arn:aws:iam::444455556666:role/DevPowerUser\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws_cfg))

    assert clync_share_client.list_profiles_for_account("111122223333") == [
        "team-pu",
        "team-admin",
        "team-ro",
    ]
    assert clync_share_client.list_profiles_for_account("444455556666") == ["assumed-role"]

    seen_profiles: list[str | None] = []

    def fake_invoke(fn_arn, action, params, *, profile=None, region=None):
        seen_profiles.append(profile)
        return {
            "owner": "alice",
            "modes": ["ask"],
            "tools": ["ask_alice"],
            "caller_arn": "arn:aws:sts::111122223333:assumed-role/AWSPowerUserAccess/bob",
        }

    monkeypatch.setattr(clync_share_client, "invoke_share_lambda", fake_invoke)
    entry = clync_share_client.connect_endpoint(
        "arn:aws:lambda:us-east-1:111122223333:function:clync-share-alice"
    )
    assert seen_profiles == ["team-pu"]
    assert entry["profile"] == "team-pu"
    assert clync_share_client.load_shares()["endpoints"]["alice"]["profile"] == "team-pu"





def test_invoke_share_lambda_never_replays_a_signed_proof(monkeypatch):
    """A dropped connection must surface at once: a transport retry would resend the same signed proof."""
    import socket
    import threading

    seen: list[bytes] = []
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            seen.append(conn.recv(65536))
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{srv.getsockname()[1]}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example")
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    try:
        with pytest.raises(Exception):
            clync_share_client.invoke_share_lambda(
                "arn:aws:lambda:us-east-1:111122223333:function:clync-share-alice", "ingest", {}
            )
    finally:
        srv.close()
    assert len(seen) == 1


def _lambda_error_payload(exc: Exception) -> bytes:
    """What the Lambda Python runtime returns for an unhandled exception."""
    return json.dumps({"errorMessage": str(exc), "errorType": type(exc).__name__}).encode("utf-8")


class _FunctionErrorLambda:
    def __init__(self, payload: bytes):
        self._payload = payload

    def invoke(self, **_kw):
        return {"FunctionError": "Unhandled", "Payload": io.BytesIO(self._payload)}


def _proxy_facing_a_dead_connection(monkeypatch, cluster_status: str) -> None:
    import psycopg

    for name, value in {
        "CLYNC_DB_SCHEMA": "clync_alice",
        "CLYNC_DB_HOST": "db.example.com",
        "CLYNC_DB_USER": "clync_alice",
        "CLYNC_DB_CLUSTER_RESOURCE_ID": "cluster-EXAMPLE",
        "AWS_REGION": "us-east-1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(dbproxy, "_db_token", lambda *a: "token")

    def refuse(**_kw):
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    monkeypatch.setattr(dbproxy.psycopg, "connect", refuse)

    class _RDS:
        def describe_db_clusters(self, Filters):
            assert Filters == [{"Name": "db-cluster-resource-id", "Values": ["cluster-EXAMPLE"]}]
            return {"DBClusters": [{"DBClusterIdentifier": "example-cluster", "Status": cluster_status}]}

    monkeypatch.setattr(dbproxy.boto3, "client", lambda svc, **kw: _RDS())


def test_a_stopped_database_reaches_the_push_client_as_unavailable_through_the_proxy_and_the_share_lambda(
    monkeypatch, handler
):
    _proxy_facing_a_dead_connection(monkeypatch, "stopped")
    with pytest.raises(Exception) as proxy_err:
        dbproxy.lambda_handler({"op": "delete_units", "args": {"unit_ids": ["u1"]}}, None)

    monkeypatch.setattr(handler, "_LAMBDA_CLIENT", _FunctionErrorLambda(_lambda_error_payload(proxy_err.value)))
    with pytest.raises(Exception) as share_err:
        handler._db("delete_units", unit_ids=["u1"])

    class _Session:
        def __init__(self, **_kw):
            pass

        def client(self, _svc, **_kw):
            return _FunctionErrorLambda(_lambda_error_payload(share_err.value))

    monkeypatch.setattr("boto3.Session", _Session)
    monkeypatch.setattr(clync_share_client, "build_sts_proof", lambda *a, **k: {})
    with pytest.raises(clync_share_client.ShareDatabaseUnavailable, match="example-cluster is stopped"):
        clync_share_client.invoke_share_lambda(
            "arn:aws:lambda:us-east-1:111122223333:function:clync-share-alice", "delete_units", {"unit_ids": ["u1"]}
        )


def test_a_connection_failure_on_a_running_database_stays_an_error(monkeypatch):
    import psycopg

    _proxy_facing_a_dead_connection(monkeypatch, "available")
    with pytest.raises(psycopg.OperationalError, match="server closed"):
        dbproxy.lambda_handler({"op": "delete_units", "args": {"unit_ids": ["u1"]}}, None)

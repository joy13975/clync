"""Two-sided clync-share layout: asker-account connect, role policies, db-proxy package."""
from __future__ import annotations

import ast
from collections import Counter
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _d in (ROOT / "share-client", ROOT / "cloud"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import clync_share_client  # noqa: E402
import deploy  # noqa: E402
import search  # noqa: E402
import scope_topics  # noqa: E402
import store  # noqa: E402
from clync_cipher import dense_literal  # noqa: E402

HOSTING_ACCOUNT = "444455556666"
ASKER_ACCOUNT = "111122223333"
SHARE_ARN = f"arn:aws:lambda:us-east-1:{HOSTING_ACCOUNT}:function:clync-share-alice"


def _statements(policy: dict) -> list[dict]:
    return policy["Statement"]


def _actions(policy: dict) -> list[str]:
    out: list[str] = []
    for st in _statements(policy):
        acts = st["Action"]
        out.extend([acts] if isinstance(acts, str) else acts)
    return out


@pytest.fixture
def aws_profiles(tmp_path, monkeypatch):
    cfg = tmp_path / "aws_config"
    cfg.write_text(
        f"[profile owner-admin]\nsso_account_id = {HOSTING_ACCOUNT}\nsso_role_name = AWSAdministratorAccess\n\n"
        f"[profile asker-pu]\nsso_account_id = {ASKER_ACCOUNT}\nsso_role_name = AWSPowerUserAccess\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("CLYNC_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("AWS_PROFILE", raising=False)


def _record_invocations(monkeypatch) -> list[str | None]:
    seen: list[str | None] = []

    def fake_invoke(fn_arn, action, params, *, profile=None, region=None):
        seen.append(profile)
        return {"owner": "alice", "modes": ["ask"], "tools": ["ask_alice"], "caller_arn": "arn", "answer": "ok"}

    monkeypatch.setattr(clync_share_client, "invoke_share_lambda", fake_invoke)
    return seen


def test_connect_with_caller_account_uses_that_accounts_profile_for_every_later_call(aws_profiles, monkeypatch):
    seen = _record_invocations(monkeypatch)
    monkeypatch.setenv("AWS_PROFILE", "owner-admin")  # an explicit flag beats the environment

    entry = clync_share_client.connect_endpoint(SHARE_ARN, caller_account=ASKER_ACCOUNT)
    assert entry["profile"] == "asker-pu"

    assert clync_share_client.main(["ask", "alice", "what next?"]) == 0
    assert seen == ["asker-pu", "asker-pu"]


def test_connect_without_caller_account_uses_the_arns_own_account(aws_profiles, monkeypatch):
    seen = _record_invocations(monkeypatch)
    entry = clync_share_client.connect_endpoint(SHARE_ARN)
    assert entry["profile"] == "owner-admin"
    assert seen == ["owner-admin"]


def test_connect_with_caller_account_without_a_local_profile_fails_loud(aws_profiles, monkeypatch):
    seen = _record_invocations(monkeypatch)
    with pytest.raises(RuntimeError, match="999988887777"):
        clync_share_client.connect_endpoint(SHARE_ARN, caller_account="999988887777")
    assert seen == []


class _FakeLambdaApi:
    """The data account's Lambda API: functions by name with their tags, listed in pages of two."""

    def __init__(self, functions: dict[str, dict[str, str]]):
        self.functions = functions

    def get_paginator(self, operation):
        return {"list_functions": self}[operation]

    def paginate(self):
        names = sorted(self.functions)
        for i in range(0, len(names), 2):
            yield {"Functions": [{"FunctionName": n, "FunctionArn": self._arn(n)} for n in names[i : i + 2]]}

    @staticmethod
    def _arn(name):
        return f"arn:aws:lambda:us-east-1:{ASKER_ACCOUNT}:function:{name}"

    def list_tags(self, Resource):
        return {"Tags": self.functions[Resource.rpartition(":")[2]]}


def _fake_data_account(monkeypatch, functions, *, profile_region="us-east-1"):
    """Replace boto3 sessions with one over `functions`; the dict records the profile and region asked for."""
    import boto3

    asked: dict = {}

    class Session:
        def __init__(self, profile_name=None, region_name=None):
            asked.update(profile=profile_name, region=region_name)
            self.region_name = region_name or profile_region

        def client(self, service, **_):
            return {"lambda": _FakeLambdaApi(functions)}[service]

    monkeypatch.setattr(boto3, "Session", Session)
    return asked


def _published(owner):
    """The tags `deploy-data` puts on `owner`'s proxy, for a share role of the hosting account."""
    role = f"arn:aws:iam::{HOSTING_ACCOUNT}:role/clync-share-{owner}-role"
    return deploy._dbproxy_tags({}, owner, "us-east-1", role)


def _handshakes(monkeypatch, *, refuse=(), last_push=None):
    """Handshakes by share ARN: those in `refuse` are turned away as the share Lambda does."""
    seen: list[tuple[str, str | None]] = []

    def fake_invoke(arn, action, params, *, profile=None, region=None):
        seen.append((arn, profile))
        owner = arn.rpartition("-")[2]
        if owner in refuse:
            raise RuntimeError("clync-share rejected 'handshake': unauthorized: caller role is not authorized")
        return {"owner": owner, "modes": ["ask"], "tools": [], "caller_arn": "arn", "last_push_at": (last_push or {}).get(owner)}

    monkeypatch.setattr(clync_share_client, "invoke_share_lambda", fake_invoke)
    return seen


def _shares_in_account(monkeypatch):
    return _fake_data_account(
        monkeypatch,
        {
            f"{clync_share_client.DBPROXY_NAME_PREFIX}alice": _published("alice"),
            f"{clync_share_client.DBPROXY_NAME_PREFIX}bob": _published("bob"),
            f"{clync_share_client.DBPROXY_NAME_PREFIX}carol": _published("carol"),
            f"{clync_share_client.DBPROXY_NAME_PREFIX}untagged": {"Component": "clync-share"},
            "unrelated-function": {},
        },
    )


def test_available_lists_each_share_with_owner_arn_and_last_push_and_reports_the_unusable_and_the_refused(
    aws_profiles, monkeypatch
):
    asked = _shares_in_account(monkeypatch)
    _handshakes(monkeypatch, refuse={"bob"}, last_push={"alice": "2026-11-25T09:00:00+00:00"})

    rows = clync_share_client.list_available_shares(ASKER_ACCOUNT)

    by_proxy = {r["proxy"].removeprefix(clync_share_client.DBPROXY_NAME_PREFIX): r for r in rows}
    assert sorted(by_proxy) == ["alice", "bob", "carol", "untagged"]  # the unrelated function is not a share
    assert {k: v["status"] for k, v in by_proxy.items()} == {
        "alice": "available", "bob": "refused", "carol": "available", "untagged": "unusable",
    }
    alice = by_proxy["alice"]
    assert (alice["owner"], alice["arn"], alice["last_push_at"]) == (
        "alice", f"arn:aws:lambda:us-east-1:{HOSTING_ACCOUNT}:function:clync-share-alice", "2026-11-25T09:00:00+00:00",
    )
    assert by_proxy["carol"]["last_push_at"] is None
    assert by_proxy["bob"]["arn"].endswith(":function:clync-share-bob")  # a refused share is still named
    assert by_proxy["untagged"]["detail"]
    assert asked == {"profile": "asker-pu", "region": None}  # the caller account's profile; its own region

    text = clync_share_client.format_available(rows)
    assert "2026-11-25T09:00:00+00:00" in text and "never" in text


def test_listing_takes_its_region_from_the_caller_and_fails_loud_when_there_is_none(aws_profiles, monkeypatch):
    asked = _shares_in_account(monkeypatch)
    _handshakes(monkeypatch)
    clync_share_client.list_available_shares(ASKER_ACCOUNT, region="eu-west-1")
    assert asked["region"] == "eu-west-1"

    _fake_data_account(monkeypatch, {}, profile_region=None)
    with pytest.raises(RuntimeError, match="region"):
        clync_share_client.list_available_shares(ASKER_ACCOUNT)


def test_connect_all_connects_each_askable_share_with_the_caller_profile_and_names_the_ones_it_skipped(
    aws_profiles, monkeypatch
):
    _shares_in_account(monkeypatch)
    _handshakes(monkeypatch, refuse={"bob"})

    connected, skipped = clync_share_client.connect_all_shares(ASKER_ACCOUNT)

    assert sorted(e["alias"] for e in connected) == ["alice", "carol"]
    saved = clync_share_client.load_shares()["endpoints"]
    assert {alias: ep["profile"] for alias, ep in saved.items()} == {"alice": "asker-pu", "carol": "asker-pu"}
    assert sorted(r["status"] for r in skipped) == ["refused", "unusable"]


def test_connect_all_fails_loud_when_the_account_has_no_share(aws_profiles, monkeypatch):
    _fake_data_account(monkeypatch, {"unrelated-function": {}})
    with pytest.raises(RuntimeError, match=ASKER_ACCOUNT):
        clync_share_client.connect_all_shares(ASKER_ACCOUNT)


def test_connect_takes_one_arn_or_all_shares_of_an_account_and_not_both_or_neither():
    parser = clync_share_client.argparse.ArgumentParser()
    clync_share_client.add_connect_args(parser)
    assert parser.parse_args([SHARE_ARN]).lambda_arn == SHARE_ARN
    assert parser.parse_args(["--all", "--caller-account", ASKER_ACCOUNT]).all is True
    for bad in ([], [SHARE_ARN, "--all"], ["--all"], ["--all", "--as", "x", "--caller-account", ASKER_ACCOUNT]):
        with pytest.raises(SystemExit):
            clync_share_client.run_connect(parser.parse_args(bad))


def test_a_proxy_is_tagged_with_its_owner_and_share_arn_so_the_reader_finds_both_by_listing(aws_profiles, monkeypatch):
    tags = _published("alice")
    assert tags[clync_share_client.SHARE_ARN_TAG] == SHARE_ARN
    assert tags[clync_share_client.SHARE_OWNER_TAG] == "alice"
    assert deploy._dbproxy_tags({"CostCentre": "x"}, "alice", "us-east-1", f"arn:aws:iam::{HOSTING_ACCOUNT}:role/r")["CostCentre"] == "x"
    with pytest.raises(SystemExit, match="share-role-arn"):
        deploy._dbproxy_tags({}, "alice", "us-east-1", "not-an-arn")


class _FakeInvokePolicy:
    """A function's resource policy as Lambda keeps it: an account id given as principal is stored as that account's root."""

    def __init__(self):
        self.statements: list[dict] = []

    def get_policy(self, FunctionName):
        if not self.statements:
            raise deploy.ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": ""}}, "GetPolicy")
        return {"Policy": json.dumps({"Version": "2012-10-17", "Statement": self.statements})}

    def add_permission(self, *, FunctionName, StatementId, Action, Principal):
        if any(s["Sid"] == StatementId for s in self.statements):
            raise deploy.ClientError({"Error": {"Code": "ResourceConflictException", "Message": ""}}, "AddPermission")
        self.statements.append(
            {"Sid": StatementId, "Effect": "Allow", "Principal": {"AWS": f"arn:aws:iam::{Principal}:root"}, "Action": Action}
        )

    def remove_permission(self, *, FunctionName, StatementId):
        self.statements = [s for s in self.statements if s["Sid"] != StatementId]


def _may_invoke(lam):
    return sorted(
        s["Principal"]["AWS"].split(":")[4] for s in lam.statements if s["Action"] == deploy.ACTION_LAMBDA_INVOKE
    )


def test_the_asker_account_may_invoke_the_share_lambda_and_a_redeploy_for_another_account_leaves_only_the_new_one():
    lam = _FakeInvokePolicy()

    deploy._allow_asker_account_to_invoke(lam, "clync-share-alice", ASKER_ACCOUNT, HOSTING_ACCOUNT)
    deploy._allow_asker_account_to_invoke(lam, "clync-share-alice", ASKER_ACCOUNT, HOSTING_ACCOUNT)
    assert _may_invoke(lam) == [ASKER_ACCOUNT]

    deploy._allow_asker_account_to_invoke(lam, "clync-share-alice", "999988887777", HOSTING_ACCOUNT)
    assert _may_invoke(lam) == ["999988887777"]


def test_an_asker_account_that_is_the_hosting_account_needs_no_statement_and_clears_an_earlier_one():
    lam = _FakeInvokePolicy()
    deploy._allow_asker_account_to_invoke(lam, "clync-share-alice", ASKER_ACCOUNT, HOSTING_ACCOUNT)

    deploy._allow_asker_account_to_invoke(lam, "clync-share-alice", HOSTING_ACCOUNT, HOSTING_ACCOUNT)

    assert _may_invoke(lam) == []


def test_share_role_may_invoke_only_the_owners_dbproxy_and_never_connect_to_the_database():
    proxy_arn = deploy._dbproxy_arn("us-east-1", ASKER_ACCOUNT, "alice")
    policy = deploy._share_role_policy("alice", "staging-bucket", proxy_arn)

    invokes = [st for st in _statements(policy) if deploy.ACTION_LAMBDA_INVOKE in st["Action"]]
    assert [st["Resource"] for st in invokes] == [proxy_arn]
    assert not [a for a in _actions(policy) if a.startswith(("rds-db:", "kms:", "ec2:"))]


def test_dbproxy_role_connects_as_the_owner_user_only_and_has_no_kms_access():
    policy = deploy._dbproxy_role_policy("us-east-1", ASKER_ACCOUNT, "cluster-ABC", "clync_alice")

    assert sorted(_actions(policy)) == ["rds-db:connect", "rds:DescribeDBClusters"]
    assert [st["Resource"] for st in _statements(policy) if "rds-db:connect" in st["Action"]] == [
        f"arn:aws:rds-db:us-east-1:{ASKER_ACCOUNT}:dbuser:cluster-ABC/clync_alice"
    ]


def test_dbproxy_zip_contains_everything_the_proxy_imports():
    with zipfile.ZipFile(io.BytesIO(deploy._build_dbproxy_zip())) as zf:
        names = set(zf.namelist())
        assert {"store.py", "dbproxy.py"} <= names
        # Linux arm64 wheel, not the build machine's
        assert any(n.startswith("psycopg_binary/") and "aarch64-linux" in n for n in names)
        top_level = {n.split("/")[0].removesuffix(".py") for n in names}
        imported: set[str] = set()
        for module in ("store.py", "dbproxy.py"):
            for node in ast.walk(ast.parse(zf.read(module))):
                if isinstance(node, ast.Import):
                    imported.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    imported.add(node.module.split(".")[0])
    provided_by_runtime = set(sys.stdlib_module_names) | {"boto3", "botocore"}
    assert imported - provided_by_runtime <= top_level


SCOPE = {
    "origins": ["claude_code", "chatgpt"],
    "path_prefixes": ["/work/ao", "/Users/example/work"],
    "projects": {},
    "accounts": {},
    "deny_keywords": [],
}


@pytest.mark.parametrize(
    ("source", "cwd", "expected"),
    [
        ("claude_code", "/work/ao", True),
        ("claude_code", "/work/ao/service/src", True),
        ("claude_code", "/Users/example/work/tool", True),
        ("claude_code", "/Users/example/private", False),
        ("claude_code", "/work/aox", False),
        ("claude_code", "/work", False),
        ("chatgpt", None, True),
        ("codex_cli", "/work/ao/service", False),
        ("codex_cli", None, False),
    ],
)
def test_unit_is_in_scope_when_origin_allowed_and_directory_under_a_prefix(source, cwd, expected):
    assert deploy._unit_in_scope(source, cwd, None, SCOPE, account=None) is expected


def _build(origins, prefixes, *, projects=(), accounts=(), deny=(), dir_origins=(), store_projects=None, store_accounts=None):
    return deploy._build_scope(
        origins,
        prefixes,
        [list(p) for p in projects],
        [list(a) for a in accounts],
        list(deny),
        dir_origins=set(dir_origins),
        store_projects=store_projects or {},
        store_accounts=store_accounts or {},
    )


def test_scope_prefixes_expand_the_home_directory_and_slash_means_every_directory(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/example")
    scope = _build(["claude_code"], ["~/work/", "/"], dir_origins={"claude_code"})
    assert scope["path_prefixes"] == ["/", "/Users/example/work"]
    assert deploy._unit_in_scope("claude_code", "/opt/anything", None, scope, account=None)


def test_an_allowed_origin_that_carries_directories_needs_a_prefix():
    with pytest.raises(SystemExit, match="claude_code"):
        _build(["claude_code"], [], dir_origins={"claude_code", "codex_cli"})
    scope = _build(["chatgpt"], [], dir_origins={"claude_code"})
    assert scope["path_prefixes"] == []


def _unit(unit_id, source, *, cwd=None, project_name=None, account=None):
    return {"unit_id": unit_id, "source": source, "cwd": cwd, "project_name": project_name, "org_uuid": account}


def test_insight_is_in_scope_only_when_every_source_unit_is_and_unknown_provenance_is_out():
    units = [
        _unit("in-1", "claude_code", cwd="/work/ao/a"),
        _unit("in-2", "chatgpt"),
        _unit("out-1", "claude_code", cwd="/Users/example/private"),
        _unit("dream-all-in", "dream"),
        _unit("dream-mixed", "dream"),
        _unit("dream-all-out", "dream"),
        _unit("dream-orphan", "dream"),
    ]
    evidence = [
        ("dream-all-in", "in-1", 0),
        ("dream-all-in", "in-2", 0),
        ("dream-mixed", "in-1", 0),
        ("dream-mixed", "out-1", 0),
        ("dream-all-out", "out-1", 0),
    ]
    in_scope, unknown = deploy._scope_unit_ids(units, evidence, SCOPE, set())
    assert in_scope == {"in-1", "in-2", "dream-all-in"}
    assert unknown == 1


PROJECT_SCOPE = {**SCOPE, "projects": {"chatgpt": ["Work", "Side Project"]}}


@pytest.mark.parametrize(
    ("project", "scope", "expected"),
    [
        ("Work", PROJECT_SCOPE, True),
        ("Side Project", PROJECT_SCOPE, True),
        ("Hobby", PROJECT_SCOPE, False),
        ("work", PROJECT_SCOPE, False),
        (None, PROJECT_SCOPE, False),
        ("Hobby", SCOPE, True),
        (None, SCOPE, True),
    ],
)
def test_web_chat_follows_its_origins_project_list_when_it_has_one(project, scope, expected):
    assert deploy._unit_in_scope("chatgpt", None, project, scope, account=None) is expected


def test_a_project_list_never_restricts_units_with_a_directory_and_other_origins_stay_out():
    scope = {**PROJECT_SCOPE, "projects": {"chatgpt": ["Work"], "claude_code": ["Work"]}}
    assert deploy._unit_in_scope("claude_code", "/work/ao/a", None, scope, account=None)
    assert deploy._unit_in_scope("claude_code", "/work/ao/a", "Other", scope, account=None)
    assert not deploy._unit_in_scope("claude_ai", None, "Work", scope, account=None)


def test_scope_records_project_lists_per_origin_and_keeps_names_with_spaces():
    scope = _build(
        ["chatgpt", "claude_ai"],
        [],
        projects=[["chatgpt", "Side Project"], ["chatgpt", "Work"], ["chatgpt", "Work"]],
        store_projects={"chatgpt": {"Work", "Side Project", "Hobby"}, "claude_ai": {"Docs"}},
    )
    assert scope["projects"] == {"chatgpt": ["Side Project", "Work"]}


def test_a_project_list_for_a_disallowed_origin_is_refused():
    with pytest.raises(SystemExit, match="claude_ai"):
        _build(["chatgpt"], [], projects=[["claude_ai", "Docs"]], store_projects={"claude_ai": {"Docs"}})


def test_an_unknown_project_name_is_refused_and_the_existing_projects_are_named():
    with pytest.raises(SystemExit) as err:
        _build(["chatgpt"], [], projects=[["chatgpt", "Wrk"]], store_projects={"chatgpt": {"Work", "Hobby"}})
    message = str(err.value)
    assert "Wrk" in message and "Work" in message and "Hobby" in message


def test_a_scope_file_without_a_project_section_means_no_project_restriction(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    deploy._scope_path("alice").write_text('{"origins": ["chatgpt"], "path_prefixes": []}')
    scope = deploy._load_scope("alice")
    assert deploy._unit_in_scope("chatgpt", None, "Anything", scope, account="org-a")
    assert deploy._unit_in_scope("chatgpt", None, None, scope, account=None)
    assert scope["deny_keywords"] == []


def test_insight_from_an_in_project_chat_and_an_out_of_project_chat_is_out():
    units = [
        _unit("chat-work", "chatgpt", project_name="Work"),
        _unit("chat-hobby", "chatgpt", project_name="Hobby"),
        _unit("chat-none", "chatgpt"),
        _unit("dream-work-only", "dream"),
        _unit("dream-mixed", "dream"),
        _unit("dream-with-unprojected", "dream"),
    ]
    evidence = [
        ("dream-work-only", "chat-work", 0),
        ("dream-mixed", "chat-work", 0),
        ("dream-mixed", "chat-hobby", 0),
        ("dream-with-unprojected", "chat-work", 0),
        ("dream-with-unprojected", "chat-none", 0),
    ]
    scope = {**SCOPE, "origins": ["chatgpt"], "projects": {"chatgpt": ["Work"]}}
    in_scope, unknown = deploy._scope_unit_ids(units, evidence, scope, set())
    assert in_scope == {"chat-work", "dream-work-only"}
    assert unknown == 0


def test_survey_breaks_web_chats_down_by_account_then_project_and_says_when_no_account_is_recorded():
    counts = {
        "chatgpt": {None: {"Work": 5, "Hobby": 2, None: 7}},
        "claude_ai": {"org-a": {"Docs": 4, None: 1}, "org-b": {None: 3}},
    }
    survey = deploy._survey_web_chats(counts)
    assert survey["chatgpt"]["accounts"] == deploy.ACCOUNT_NOT_RECORDED
    assert survey["chatgpt"]["by_project"] == {"Work": 5, "Hobby": 2}
    assert survey["claude_ai"]["accounts"] == {
        "org-a": {"units": 5, "by_project": {"Docs": 4}, "no_project": 1},
        "org-b": {"units": 3, "by_project": {}, "no_project": 3},
    }
    assert survey["claude_ai"]["units"] == 8


def test_push_refuses_to_run_without_a_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    with pytest.raises(SystemExit, match="scope-set"):
        deploy.cmd_push(deploy.argparse.Namespace(owner="alice"))


@pytest.fixture
def daily_push_home(tmp_path, monkeypatch):
    """A data home and a daily-sync job on disk, both temporary; the owner starts with no scope."""
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    monkeypatch.setattr(deploy.clync, "SHARE_PUSH_FILE", tmp_path / "share_daily_push.json")
    job = tmp_path / "io.clync.sync.plist"
    job.write_bytes(b"")
    monkeypatch.setattr(deploy.clync, "PLIST_PATH", job)
    return tmp_path


def _daily(enable: bool):
    if enable:
        return deploy.main(["daily-push-on", "--owner", "alice", "--push-profile", "push-alice"])
    return deploy.main(["daily-push-off", "--owner", "alice"])


def test_turning_the_daily_push_on_refuses_without_a_scope_a_topic_decision_or_a_deployment(daily_push_home):
    with pytest.raises(SystemExit, match="scope-set"):
        _daily(True)

    deploy._write_private_json(deploy._scope_path("alice"), {"origins": ["chatgpt"], "path_prefixes": []})
    with pytest.raises(SystemExit, match="scope-topics"):
        _daily(True)

    topic = {"id": 1, "segments": 3, "approved": True, "threshold": 0.5, "centroid": [1.0, 0.0]}
    deploy._write_private_json(deploy._scope_path("alice"), {"origins": ["chatgpt"], "path_prefixes": [], "topics": [topic]})
    with pytest.raises(SystemExit, match="deployment"):
        _daily(True)

    assert deploy.clync.share_push_owners() == []


def test_the_daily_push_is_turned_on_and_off_for_an_owner_and_needs_the_daily_sync_installed(daily_push_home, monkeypatch):
    topic = {"id": 1, "segments": 3, "approved": True, "threshold": 0.5, "centroid": [1.0, 0.0]}
    deploy._write_private_json(deploy._scope_path("alice"), {"origins": ["chatgpt"], "path_prefixes": [], "topics": [topic]})
    deploy._save_state("alice", {"lambda_arn": SHARE_ARN, "region": "us-east-1", "push_user_arn": PUSH_USER_ARN})
    _push_identity_session(monkeypatch, PUSH_USER_ARN)

    assert _daily(True) == 0
    assert deploy.clync.share_push_owners() == ["alice"]
    assert _daily(False) == 0
    assert deploy.clync.share_push_owners() == []

    monkeypatch.setattr(deploy.clync, "PLIST_PATH", daily_push_home / "missing.plist")
    with pytest.raises(SystemExit, match="clync install"):
        _daily(True)


def test_a_scheduled_push_that_is_refused_alerts_loudly_and_counts_as_failed(daily_push_home, monkeypatch):
    # the push runs as the real command in a child process; with no scope saved it refuses before any AWS call
    monkeypatch.setenv("CLYNC_DATA_HOME", str(daily_push_home))
    deploy.clync.set_share_push("alice", True)
    alerts: list[tuple[str, str, str]] = []
    monkeypatch.setattr(deploy.clync, "notify", lambda level, title, message: alerts.append((level, title, message)))

    failed = deploy.clync._scheduled_share_pushes()

    assert failed == 1
    [(level, title, message)] = alerts
    assert level == deploy.clync.NOTIFY_FAIL and "alice" in title and "alice" in message


def test_a_scheduled_push_alerts_about_leftovers_it_holds_for_the_first_time_and_never_again_for_the_same_ones(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    alerts: list[tuple[str, str, str, dict]] = []
    monkeypatch.setattr(
        deploy.clync, "notify", lambda level, title, message, **kw: alerts.append((level, title, message, kw))
    )
    state: dict = {}

    deploy._record_leftovers("alice", state, ["a@0", "b@0"], alert=True)
    assert len(alerts) == 1
    level, title, message, kw = alerts[0]
    assert level == deploy.clync.NOTIFY_WARN and "alice" in title and "2" in kw.get("subtitle", "")
    assert "scope-leftovers --owner alice" in message

    deploy._record_leftovers("alice", state, ["a@0", "b@0"], alert=True)  # nothing new
    assert len(alerts) == 1

    deploy._record_leftovers("alice", state, ["a@0", "b@0", "c@0"], alert=True)
    assert len(alerts) == 2 and "1" in alerts[1][3]["subtitle"] and "3" in alerts[1][3]["subtitle"]  # one new, three held

    deploy._record_leftovers("alice", state, ["a@0", "b@0", "c@0", "d@0"], alert=False)  # an interactive push shows its own list
    assert len(alerts) == 2
    assert deploy._load_state("alice")["held_leftovers"] == ["a@0", "b@0", "c@0", "d@0"]


def _record_deletions(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_invoke(arn, action, params, **_kw):
        calls.append((action, params))
        if action == store.delete_units.__name__:
            return {"deleted": len(params["unit_ids"])}
        return {"deleted": {"messages": 7, "chunks": 5}}

    monkeypatch.setattr(deploy.share_client, "invoke_share_lambda", fake_invoke)
    return calls


def test_units_pushed_before_and_now_out_of_scope_are_deleted_and_leave_the_watermark(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    calls = _record_deletions(monkeypatch)
    stamp = "2026-11-01T00:00:00+00:00"
    state = {"lambda_arn": SHARE_ARN, "region": "us-east-1", "pushed_units": {"keep": stamp, "drop-1": stamp, "drop-2": stamp}}
    whole = [(0, scope_topics.UNBOUNDED)]

    removed = deploy._remove_out_of_scope(
        owner="alice", state=state, profile=None, desired={"keep": whole, "new": whole}, batch_size=1
    )

    assert removed["units"] == 2
    assert sorted(p["unit_ids"][0] for action, p in calls if action == store.delete_units.__name__) == ["drop-1", "drop-2"]
    assert deploy._load_state("alice")["pushed_units"] == {"keep": stamp}


def test_a_segment_pushed_before_and_now_excluded_is_deleted_by_its_message_range_and_leaves_the_watermark(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    calls = _record_deletions(monkeypatch)
    stamp = "2026-11-01T00:00:00+00:00"
    end = scope_topics.UNBOUNDED
    state = {
        "lambda_arn": SHARE_ARN,
        "region": "us-east-1",
        "pushed_units": {"split": stamp, "unchanged": stamp, "pushed-whole": stamp},
        # a unit pushed before ranges were recorded was pushed whole
        "pushed_ranges": {"split": [[0, 9], [20, end]], "unchanged": [[0, end]]},
    }
    desired = {"split": [(0, 9)], "unchanged": [(0, end)], "pushed-whole": [(0, 4), (10, end)]}

    removed = deploy._remove_out_of_scope(owner="alice", state=state, profile=None, desired=desired, batch_size=10)

    ranges = [r for action, p in calls if action == store.delete_ranges.__name__ for r in p["ranges"]]
    assert sorted((r["unit_id"], r["from_idx"], r["to_idx"]) for r in ranges) == [
        ("pushed-whole", 5, 9),
        ("split", 20, end),
    ]
    assert not [action for action, _ in calls if action == store.delete_units.__name__]
    assert removed == {"units": 0, "messages": 7, "chunks": 5}
    saved = deploy._load_state("alice")
    assert saved["pushed_ranges"]["split"] == [[0, 9]]
    assert saved["pushed_ranges"]["pushed-whole"] == [[0, 4], [10, end]]
    assert saved["pushed_ranges"]["unchanged"] == [[0, end]]


def test_survey_aggregates_directories_one_level_and_drills_into_one_prefix(monkeypatch):
    monkeypatch.setenv("HOME", "/Users/example")
    cwd_counts = {
        ("/Users/example/work/a/src", "claude_code"): 3,
        ("/Users/example/work/a", "claude_code"): 1,
        ("/Users/example/work/b", "codex_cli"): 2,
        ("/Users/example/play/game", "claude_code"): 4,
        ("/opt/tool/x", "claude_code"): 5,
    }
    top = deploy._aggregate_directories(cwd_counts, under=None)
    assert top == {
        "~/work": {"units": 6, "by_origin": {"claude_code": 4, "codex_cli": 2}},
        "~/play": {"units": 4, "by_origin": {"claude_code": 4}},
        "/opt": {"units": 5, "by_origin": {"claude_code": 5}},
    }
    under = deploy._aggregate_directories(cwd_counts, under="~/work")
    assert under == {
        "~/work/a": {"units": 4, "by_origin": {"claude_code": 4}},
        "~/work/b": {"units": 2, "by_origin": {"codex_cli": 2}},
    }


ACCOUNT_SCOPE = {**SCOPE, "origins": ["claude_ai", "chatgpt"], "accounts": {"claude_ai": ["org-a"]}}


@pytest.mark.parametrize(
    ("source", "account", "expected"),
    [
        ("claude_ai", "org-a", True),
        ("claude_ai", "org-b", False),
        ("claude_ai", None, False),
        ("chatgpt", None, True),
    ],
)
def test_web_chat_is_in_scope_only_from_a_listed_account_when_its_origin_has_an_account_list(source, account, expected):
    assert deploy._unit_in_scope(source, None, None, ACCOUNT_SCOPE, account=account) is expected


def test_account_and_project_lists_both_have_to_admit_a_web_chat():
    scope = {**ACCOUNT_SCOPE, "projects": {"claude_ai": ["Docs"]}}
    assert deploy._unit_in_scope("claude_ai", None, "Docs", scope, account="org-a")
    assert not deploy._unit_in_scope("claude_ai", None, "Other", scope, account="org-a")
    assert not deploy._unit_in_scope("claude_ai", None, "Docs", scope, account="org-b")


def test_an_account_list_never_restricts_units_with_a_directory():
    scope = {**ACCOUNT_SCOPE, "origins": ["claude_code"], "accounts": {"claude_code": ["org-a"]}}
    assert deploy._unit_in_scope("claude_code", "/work/ao/a", None, scope, account=None)


def test_an_unknown_account_is_refused_and_the_existing_accounts_are_named():
    with pytest.raises(SystemExit) as err:
        _build(["claude_ai"], [], accounts=[["claude_ai", "org-x"]], store_accounts={"claude_ai": {"org-a", "org-b"}})
    message = str(err.value)
    assert "org-x" in message and "org-a" in message and "org-b" in message


def test_an_account_for_an_origin_that_records_none_is_refused():
    with pytest.raises(SystemExit, match="chatgpt"):
        _build(["chatgpt"], [], accounts=[["chatgpt", "alice@example.com"]], store_accounts={"claude_ai": {"org-a"}})


def test_a_listed_account_is_recorded_in_the_scope():
    scope = _build(["claude_ai"], [], accounts=[["claude_ai", "org-a"]], store_accounts={"claude_ai": {"org-a", "org-b"}})
    assert scope["accounts"] == {"claude_ai": ["org-a"]}


def test_a_blank_deny_keyword_is_refused():
    with pytest.raises(SystemExit):
        _build(["chatgpt"], [], deny=["  "])


def test_insight_whose_source_unit_was_denied_is_out_and_so_is_a_denied_insight():
    units = [
        _unit("chat-kept", "chatgpt"),
        _unit("chat-denied", "chatgpt"),
        _unit("dream-kept", "dream"),
        _unit("dream-source-denied", "dream"),
        _unit("dream-itself-denied", "dream"),
    ]
    evidence = [
        ("dream-kept", "chat-kept", 0),
        ("dream-source-denied", "chat-kept", 0),
        ("dream-source-denied", "chat-denied", 0),
        ("dream-itself-denied", "chat-kept", 0),
    ]
    in_scope, _ = deploy._scope_unit_ids(units, evidence, SCOPE, {"chat-denied", "dream-itself-denied"})
    assert in_scope == {"chat-kept", "dream-kept"}


def _add_unit(con, unit_id, source, title, messages=(), *, cwd=None, project_name=None, org_uuid=None, summary=None):
    con.execute(
        "INSERT INTO units (unit_id, kind, source, title, summary, cwd, project_name, org_uuid, updated_at, synced_at) "
        "VALUES (%s, 'chat', %s, %s, %s, %s, %s, %s, '2026-11-01T00:00:00+00:00', now())",
        (unit_id, source, title, summary, cwd, project_name, org_uuid),
    )
    for i, text in enumerate(messages):
        con.execute(
            "INSERT INTO messages (unit_id, msg_id, idx, sender, text) VALUES (%s, %s, %s, 'user', %s)",
            (unit_id, f"{unit_id}#{i}", i, text),
        )


@pytest.fixture
def populated_store(pg_test_db, tmp_path, monkeypatch):
    import clync

    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    monkeypatch.setenv("HOME", "/Users/example")
    with clync.connect_pg() as con:
        _add_unit(con, "title-hit", "claude_code", "Résumé draft", ["plain"], cwd="/Users/example/work/cards")
        _add_unit(con, "message-hit", "chatgpt", "Weekend plans", ["my RÉSUMÉ team", "again résumé"], project_name="Hobby")
        _add_unit(
            con, "summary-hit", "claude_ai", "Notes", ["plain"], project_name="Docs", org_uuid="org-a", summary="about résumé"
        )
        _add_unit(con, "many-hits", "chatgpt", "Cards", ["résumé 1", "résumé 2", "résumé 3"], project_name="Hobby")
        _add_unit(con, "clean", "chatgpt", "Quarterly planning", ["roadmap"], project_name="Hobby")
        _add_unit(con, "outside-scope", "claude_code", "Résumé site", ["résumé"], cwd="/Users/example/private/site")
        con.commit()
    return clync


ALL_RESUME = {"title-hit", "message-hit", "summary-hit", "many-hits", "outside-scope"}


@pytest.mark.parametrize(
    ("keyword", "expected"),
    [
        ("résumé", ALL_RESUME),
        ("RÉSUMÉ", ALL_RESUME),
        ("draft", {"title-hit"}),
        ("weekend", {"message-hit"}),
        ("resum", set()),
    ],
)
def test_a_deny_keyword_matches_titles_summaries_and_messages_ignoring_case_as_a_literal_substring(
    populated_store, keyword, expected
):
    with populated_store.connect_pg() as con:
        assert deploy._keyword_hits(con, keyword).unit_ids() == expected


def test_a_keyword_with_regex_or_like_characters_is_matched_literally(populated_store):
    with populated_store.connect_pg() as con:
        _add_unit(con, "dotted", "chatgpt", "v1.2 notes", ["50% done"])
        con.commit()
        assert deploy._keyword_hits(con, "1.2").unit_ids() == {"dotted"}
        assert deploy._keyword_hits(con, "1.x").unit_ids() == set()
        assert deploy._keyword_hits(con, "50%").unit_ids() == {"dotted"}
        assert deploy._keyword_hits(con, "5%").unit_ids() == set()


def _snapshot(con):
    units = con.execute("SELECT * FROM units ORDER BY unit_id").fetchall()
    messages = con.execute("SELECT * FROM messages ORDER BY unit_id, idx").fetchall()
    return units, messages


def test_the_deny_dry_run_reports_what_a_keyword_would_drop_and_changes_nothing(populated_store, capsys):
    scope = _build(["claude_code", "chatgpt", "claude_ai"], ["/Users/example/work"], dir_origins={"claude_code"})
    deploy._write_private_json(deploy._scope_path("alice"), scope)
    scope_file_before = deploy._scope_path("alice").read_bytes()
    with populated_store.connect_pg() as con:
        store_before = _snapshot(con)

    deploy.main(["scope-test-deny", "--owner", "alice", "--keyword", "résumé", "--keyword", "roadmap", "--sample", "3"])

    resume, roadmap = json.loads(capsys.readouterr().out)["keywords"]
    assert resume["excluded"] == 4  # "outside-scope" holds the word but is already out of scope
    assert resume["by_origin"] == {"chatgpt": 2, "claude_ai": 1, "claude_code": 1}
    assert resume["by_directory"]["~/work"]["units"] == 1
    assert resume["by_project"] == {"chatgpt": {"Hobby": 2}, "claude_ai": {"Docs": 1}}
    assert roadmap["excluded"] == 1
    assert len({item["title"] for item in resume["sample"]}) == 3  # one per unit, though "many-hits" matches 3 times
    assert all("résumé" in item["window"].lower() for item in resume["sample"])
    assert deploy._scope_path("alice").read_bytes() == scope_file_before
    with populated_store.connect_pg() as con:
        assert _snapshot(con) == store_before


def test_scope_set_records_deny_keywords_and_a_recorded_account_and_scope_show_prints_them_readably(
    populated_store, capsys
):
    deploy.main(
        ["scope-set", "--owner", "alice", "--origin", "claude_ai", "--account", "claude_ai", "org-a", "--deny", "résumé"]
    )
    capsys.readouterr()
    deploy.main(["scope-show", "--owner", "alice"])
    shown = capsys.readouterr().out
    assert "résumé" in shown
    scope = json.loads(shown)
    assert scope["accounts"] == {"claude_ai": ["org-a"]}
    assert scope["deny_keywords"] == ["résumé"]

    with pytest.raises(SystemExit, match="org-x"):
        deploy.main(["scope-set", "--owner", "alice", "--origin", "claude_ai", "--account", "claude_ai", "org-x"])


# --- content rules: segments, topics, leftovers, meaning -----------------------------------------

END = scope_topics.UNBOUNDED
PLANTED_SIZES = (30, 20, 12, 8)


def _near(centre, count, noise, rng):
    """`count` unit vectors scattered around `centre`."""
    return scope_topics.unit_vector(centre + noise * rng.normal(size=(count, len(centre))))


def _at_similarity(centre, similarity, seed):
    """A unit vector whose cosine similarity to the unit vector `centre` is exactly `similarity`."""
    away = np.random.default_rng(seed).normal(size=len(centre))
    away = scope_topics.unit_vector(away - (away @ centre) * centre)
    return similarity * centre + np.sqrt(1 - similarity**2) * away


def _planted(dim=64, seed=1):
    """Unit vectors around four well-separated centres: (vectors, planted group of each row, the centres)."""
    rng = np.random.default_rng(seed)
    centres = scope_topics.unit_vector(rng.normal(size=(len(PLANTED_SIZES), dim)))
    rows = [_near(centres[g], size, 0.02, rng) for g, size in enumerate(PLANTED_SIZES)]
    groups = [g for g, size in enumerate(PLANTED_SIZES) for _ in range(size)]
    return np.vstack(rows), np.array(groups), centres


def test_grouping_puts_each_planted_group_in_one_topic_and_the_same_input_gives_the_same_topics():
    x, groups, _ = _planted()
    weights = np.ones(len(x))
    centres, thresholds = scope_topics.group(x, weights, len(PLANTED_SIZES))
    nearest, _, fits = scope_topics.assign(x, centres, thresholds)

    topic_of_group = [set(nearest[groups == g]) for g in range(len(PLANTED_SIZES))]
    assert all(len(t) == 1 for t in topic_of_group)
    assert len({next(iter(t)) for t in topic_of_group}) == len(PLANTED_SIZES)
    assert fits.all()  # tight groups have no outlier

    again_centres, again_thresholds = scope_topics.group(x, weights, len(PLANTED_SIZES))
    assert np.array_equal(centres, again_centres) and np.array_equal(thresholds, again_thresholds)


def test_thousands_of_near_identical_segments_collapse_and_occupy_one_topic_not_several():
    rng = np.random.default_rng(2)
    centres = scope_topics.unit_vector(rng.normal(size=(4, 64)))
    repeats = _near(centres[0], 3000, 0.02, rng)
    x = np.vstack([repeats] + [_near(c, 15, 0.02, rng) for c in centres[1:]])
    weights = np.ones(len(x))

    item = scope_topics.collapse(x, weights)

    assert len(set(item[: len(repeats)])) == 1
    assert item.max() + 1 == 4
    topic_centres, thresholds = scope_topics.group(
        scope_topics.weighted_centres(x, weights, item, 4), np.bincount(item, weights=weights), 4
    )
    nearest, _, _ = scope_topics.assign(x, topic_centres, thresholds)
    assert len(set(nearest[: len(repeats)])) == 1
    assert len(set(nearest)) == 4


def test_a_row_far_from_its_topics_bulk_is_a_leftover_even_when_one_member_is_farther():
    rng = np.random.default_rng(4)
    bulk, other = scope_topics.unit_vector(rng.normal(size=(2, 64)))
    stray = _at_similarity(bulk, 0.3, seed=5)  # a member of the topic, far out
    x = np.vstack([_near(bulk, 40, 0.02, rng), stray, _near(other, 40, 0.02, rng)])
    centres, thresholds = scope_topics.group(x, np.ones(len(x)), 2)

    drifted = _at_similarity(bulk, 0.8, seed=6)  # nearer than the stray, still nowhere near the bulk
    nearest, similarity, fits = scope_topics.assign(np.vstack([x, drifted]), centres, thresholds)

    assert similarity[-1] > similarity[len(x) // 2]  # the stray is farther than the drifted row
    assert not fits[-1]
    assert not fits[40]
    assert fits[:40].all() and fits[41:-1].all()


def test_segments_are_cut_by_chunk_text_and_appended_messages_leave_earlier_segments_unchanged(monkeypatch):
    monkeypatch.setattr(scope_topics, "SEGMENT_CHARS", 100)
    sizes = [40] * 5  # two messages fit in a segment, three would not

    before = scope_topics.segment_starts(range(5), sizes)
    after = scope_topics.segment_starts(range(8), sizes + [40] * 3)

    assert before == [0, 2, 4]
    assert after == [0, 2, 4, 6]
    closed = scope_topics.segment_ranges(before)[:-1]
    assert scope_topics.segment_ranges(after)[: len(closed)] == closed
    assert scope_topics.segment_ranges(before)[-1] == (4, END)  # the open one keeps its start and grows
    assert scope_topics.segment_ranges(after)[2] == (4, 5)


def test_a_message_with_no_chunks_stays_with_the_segment_before_it_and_the_first_segment_starts_at_zero(monkeypatch):
    monkeypatch.setattr(scope_topics, "SEGMENT_CHARS", 100)

    starts = scope_topics.segment_starts([3, 4, 9], [60, 60, 60])  # messages 0-2 and 5-8 have no chunks

    assert starts == [0, 4, 9]
    assert scope_topics.segment_ranges(starts) == [(0, 3), (4, 8), (9, END)]


def test_ranges_merge_when_touching_and_subtract_what_is_taken():
    assert scope_topics.merge_ranges([(5, 9), (0, 4), (20, END)]) == [(0, 9), (20, END)]
    assert scope_topics.subtract_ranges([(0, 9), (20, END)], [(3, 5), (25, 30)]) == [(0, 2), (6, 9), (20, 24), (31, END)]
    assert scope_topics.subtract_ranges([(0, 9)], [(0, END)]) == []


def test_an_insight_is_in_only_when_every_message_it_cites_lies_in_a_pushed_segment():
    units = [_unit("conv", "chatgpt"), _unit("whole-insight", "dream"), _unit("split-insight", "dream"),
             _unit("gone-insight", "dream"), _unit("vanished-insight", "dream")]
    evidence = [
        ("whole-insight", "conv", 3),
        ("split-insight", "conv", 3),
        ("split-insight", "conv", 12),  # in the segment that is not pushed
        ("gone-insight", "conv", 12),
        ("vanished-insight", "conv", None),  # the cited message no longer exists
    ]
    in_scope, unknown = deploy._scope_unit_ids(units, evidence, SCOPE, set(), {"conv": [(0, 9)]})
    assert in_scope == {"conv", "whole-insight"}
    assert unknown == 1


def _saved_topics(x, groups, dropped_groups):
    """The topic decision for `_planted` rows when the owner drops the planted groups listed."""
    centres, thresholds = scope_topics.group(x, np.ones(len(x)), len(PLANTED_SIZES))
    nearest, _, _ = scope_topics.assign(x, centres, thresholds)
    return [
        {
            "id": j + 1,
            "approved": groups[nearest == j][0] not in dropped_groups,
            "threshold": float(thresholds[j]),
            "centroid": centres[j].tolist(),
        }
        for j in range(len(PLANTED_SIZES))
    ]


def _content_scope(topics, *, conversations=None, segments=None, meaning=()):
    return {
        "topics": topics,
        "conversation_decisions": conversations or {},
        "segment_decisions": segments or {},
        "meaning_deny": [{"text": "m", "cutoff": cutoff, "vector": vector.tolist()} for cutoff, vector in meaning],
    }


def _segments(**vectors):
    """One whole-conversation segment per name; a None vector is a conversation with no chunks yet."""
    return [deploy._Segment(unit_id=name, first=0, last=END, chars=100, vector=v) for name, v in vectors.items()]


def _random_unit(seed, dim):
    return scope_topics.unit_vector(np.random.default_rng(seed).normal(size=dim))


def _reasons(verdicts):
    return {segment_id: v["reason"] for segment_id, v in verdicts.items()}


def test_a_segment_in_a_dropped_topic_is_out_and_one_in_an_approved_topic_is_in():
    x, groups, _ = _planted()
    scope = _content_scope(_saved_topics(x, groups, dropped_groups={1}))

    verdicts = deploy._content_verdicts(_segments(**{f"group-{g}": x[groups == g][0] for g in range(4)}), scope)

    assert _reasons(verdicts) == {"group-1@0": deploy.BY_TOPIC}


def test_a_segment_far_from_every_topic_or_without_vectors_is_a_leftover_and_one_near_a_topic_is_in():
    x, groups, centres = _planted()
    scope = _content_scope(_saved_topics(x, groups, dropped_groups=set()))
    near = _at_similarity(centres[0], 0.99, seed=7)

    verdicts = deploy._content_verdicts(_segments(far=_random_unit(99, x.shape[1]), near=near, unindexed=None), scope)

    assert _reasons(verdicts) == {"far@0": deploy.LEFTOVER, "unindexed@0": deploy.LEFTOVER}


def test_a_segment_decision_beats_a_conversation_decision_and_both_beat_the_topic_but_not_a_keyword_or_meaning_rule():
    x, groups, _ = _planted()
    vectors = {
        "in-dropped": x[groups == 1][0],
        "in-approved": x[groups == 0][0],
        "far": _random_unit(99, x.shape[1]),
        "no-vectors": None,
    }
    scope = _content_scope(
        _saved_topics(x, groups, dropped_groups={1}),
        conversations={"in-dropped": "include", "far": "include", "no-vectors": "include", "in-approved": "exclude"},
        segments={"in-approved@0": "include"},
    )
    assert deploy._content_verdicts(_segments(**vectors), scope) == {}

    scope["segment_decisions"] = {"in-approved@0": "exclude"}
    assert _reasons(deploy._content_verdicts(_segments(**vectors), scope)) == {"in-approved@0": deploy.BY_DECISION}

    assert _reasons(deploy._content_verdicts(_segments(**vectors), scope, {"far@0"})) == {
        "in-approved@0": deploy.BY_DECISION,
        "far@0": deploy.BY_KEYWORD,
    }


def test_a_meaning_rule_excludes_segments_at_or_above_its_cutoff_and_keeps_those_below():
    dim = 64
    axis = np.eye(dim)
    segments = _segments(
        **{
            "on-the-meaning": axis[0],  # similarity 1.0
            "half-way": scope_topics.unit_vector(axis[0] + axis[1]),  # about 0.71
            "unrelated": axis[2],  # 0.0
        }
    )
    accept_all = [{"id": 1, "approved": True, "threshold": -1.0, "centroid": axis[0].tolist()}]

    at_one = _content_scope(accept_all, meaning=[(1.0, axis[0])])
    assert _reasons(deploy._content_verdicts(segments, at_one)) == {"on-the-meaning@0": deploy.BY_MEANING}
    at_point_seven = _content_scope(accept_all, meaning=[(0.7, axis[0])])
    assert _reasons(deploy._content_verdicts(segments, at_point_seven)) == {
        "on-the-meaning@0": deploy.BY_MEANING,
        "half-way@0": deploy.BY_MEANING,
    }


def test_push_refuses_to_run_without_a_topic_decision_and_an_old_scope_file_has_no_content_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    deploy._scope_path("alice").write_text('{"origins": ["chatgpt"], "path_prefixes": []}')

    scope = deploy._load_scope("alice")
    assert scope["meaning_deny"] == [] and scope["conversation_decisions"] == {} and scope["segment_decisions"] == {}
    with pytest.raises(SystemExit, match="scope-topics"):
        deploy.cmd_push(deploy.argparse.Namespace(owner="alice"))


# --- the same rules on a real store ---------------------------------------------------------------

CHUNK_CHARS = 1000
SEGMENT_MESSAGES = 5  # messages per segment once `segmented` shrinks SEGMENT_CHARS


@pytest.fixture
def segmented(monkeypatch):
    monkeypatch.setattr(scope_topics, "SEGMENT_CHARS", SEGMENT_MESSAGES * CHUNK_CHARS)


def _add_chunk(con, unit_id, n, vector, *, text="x" * CHUNK_CHARS):
    """Chunk `n` of a unit: the one chunk of its message `n`."""
    con.execute(
        "INSERT INTO chunks (chunk_id, unit_id, msg_idx, chunk_idx, text, dense, sparse) "
        "VALUES (%s, %s, %s, 0, %s, %s::vector, %s::sparsevec)",
        (f"{unit_id}#{n}", unit_id, n, text, dense_literal(vector), f"{{1:1}}/{search.SPARSE_DIM}"),
    )


def _add_conversation(con, unit_id, source, title, vectors, *, cwd=None, project_name=None, words=None):
    """A conversation with one message and one chunk per vector."""
    messages = [(words or {}).get(i, f"{unit_id} message {i}") for i in range(len(vectors))]
    _add_unit(con, unit_id, source, title, messages, cwd=cwd, project_name=project_name)
    for n, vector in enumerate(vectors):
        _add_chunk(con, unit_id, n, vector)


def _run(capsys, *argv):
    """Run a deploy.py command; its JSON output, or the captured text when it prints none."""
    deploy.main([str(a) for a in argv])
    out = capsys.readouterr().out
    try:
        return json.JSONDecoder().raw_decode(out)[0]
    except json.JSONDecodeError:
        return out


SCOPE_FLAGS = ("--owner", "alice", "--origin", "claude_code", "--origin", "chatgpt", "--path-prefix", "/Users/example/work")


def _in_scope(clync, owner="alice"):
    with clync.connect_pg() as con:
        return deploy._resolve_scope(con, deploy._load_scope(owner))


@pytest.fixture
def clean_store(pg_test_db, tmp_path, monkeypatch):
    import clync

    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    monkeypatch.setenv("HOME", "/Users/example")
    return clync


def _two_centres():
    return scope_topics.unit_vector(np.random.default_rng(3).normal(size=(2, search.DENSE_DIM)))


def test_a_long_conversation_about_two_subjects_lands_in_two_topics_and_dropping_one_pushes_only_the_other_half(
    clean_store, segmented, capsys
):
    a, b = _two_centres()
    rng = np.random.default_rng(8)
    with clean_store.connect_pg() as con:
        _add_conversation(
            con, "long", "claude_code", "Long session", [*_near(a, 10, 0.02, rng), *_near(b, 10, 0.02, rng)],
            cwd="/Users/example/work/app",
        )
        _add_conversation(con, "short-a", "chatgpt", "Subject A note", _near(a, 2, 0.02, rng))
        _add_conversation(con, "short-b", "chatgpt", "Subject B note", _near(b, 2, 0.02, rng))
        con.commit()
    _run(capsys, "scope-set", *SCOPE_FLAGS)

    proposal = _run(capsys, "scope-topics", "--owner", "alice", "--topics", 2)

    assert sorted((t["segments"], t["conversations"]) for t in proposal["topics"]) == [(3, 2), (3, 2)]
    saved = json.loads(deploy._proposal_path("alice").read_text())
    drop = next(i for i, t in enumerate(saved["topics"], 1) if np.array(t["centroid"]) @ b > np.array(t["centroid"]) @ a)
    _run(capsys, "scope-topics-set", "--owner", "alice", "--drop", drop)

    resolved = _in_scope(clean_store)

    assert resolved.kept_ranges["long"] == [(0, 9)]
    assert "short-a" in resolved.in_scope and "short-b" not in resolved.in_scope
    assert sorted(_reasons(resolved.verdicts).items()) == [
        ("long@10", deploy.BY_TOPIC), ("long@15", deploy.BY_TOPIC), ("short-b@0", deploy.BY_TOPIC),
    ]
    with clean_store.connect_pg() as con:
        msgs, chunks = deploy._wave_rows(con, {"long": resolved.kept_ranges["long"]})
    assert [m["idx"] for m in msgs] == list(range(10))
    assert sorted(c["msg_idx"] for c in chunks) == list(range(10))


def test_a_topic_of_a_few_long_segments_is_larger_than_one_of_many_short_ones(clean_store, capsys):
    a, b = _two_centres()
    rng = np.random.default_rng(9)
    with clean_store.connect_pg() as con:
        for n in range(3):  # three conversations, each a long run of text
            _add_conversation(con, f"long-{n}", "chatgpt", f"Long {n}", _near(a, 20, 0.02, rng))
        for n in range(30):  # thirty short ones
            _add_conversation(con, f"short-{n}", "chatgpt", f"Short {n}", _near(b, 1, 0.02, rng))
        con.commit()
    _run(capsys, "scope-set", "--owner", "alice", "--origin", "chatgpt")

    topics = _run(capsys, "scope-topics", "--owner", "alice", "--topics", 2)["topics"]

    assert [t["conversations"] for t in topics] == [3, 30]  # largest text first
    assert topics[0]["text"]["share"] > topics[1]["text"]["share"]
    assert topics[0]["text"]["share"] == pytest.approx(60 / 90, abs=0.01)
    assert topics[0]["text"]["chars"] == 3 * 20 * CHUNK_CHARS


def test_outliers_already_in_a_topic_are_counted_when_grouping_and_held_back_until_decided(
    clean_store, capsys
):
    a, b = _two_centres()
    rng = np.random.default_rng(10)
    with clean_store.connect_pg() as con:
        for n in range(12):
            _add_conversation(con, f"a-{n}", "chatgpt", f"A {n}", _near(a, 2, 0.02, rng))
            _add_conversation(con, f"b-{n}", "chatgpt", f"B {n}", _near(b, 2, 0.02, rng))
        _add_conversation(con, "stray", "chatgpt", "Stray", [_at_similarity(a, 0.3, 1)] * 2)
        _add_conversation(con, "drifted", "chatgpt", "Drifted", [_at_similarity(a, 0.8, 2)] * 2)
        con.commit()
    _run(capsys, "scope-set", "--owner", "alice", "--origin", "chatgpt")

    proposal = _run(capsys, "scope-topics", "--owner", "alice", "--topics", 2)

    assert proposal["leftover_at_grouping"]["segments"] == 2
    _run(capsys, "scope-topics-set", "--owner", "alice")
    resolved = _in_scope(clean_store)
    assert _reasons(resolved.verdicts) == {"stray@0": deploy.LEFTOVER, "drifted@0": deploy.LEFTOVER}
    assert not {"stray", "drifted"} & resolved.in_scope

    _run(capsys, "scope-decide", "--owner", "alice", "--include", "drifted@0", "--exclude", "stray")
    decided = _in_scope(clean_store)
    assert "drifted" in decided.in_scope and "stray" not in decided.in_scope


@pytest.fixture
def mixed_conversations(clean_store, monkeypatch, capsys):
    """Two long conversations, each with a segment in a dropped topic and two leftover segments, among 24 plain ones."""
    monkeypatch.setattr(scope_topics, "SEGMENT_CHARS", 2 * CHUNK_CHARS)  # two messages per segment
    a, b = _two_centres()
    rng = np.random.default_rng(10)
    with clean_store.connect_pg() as con:
        for n in range(12):
            _add_conversation(con, f"a-{n}", "chatgpt", f"A {n}", _near(a, 2, 0.02, rng))
            _add_conversation(con, f"b-{n}", "chatgpt", f"B {n}", _near(b, 2, 0.02, rng))
        for name in ("mixed-in", "mixed-out"):
            strays = [_at_similarity(a, 0.3, 1), _at_similarity(a, 0.3, 1), _at_similarity(a, 0.31, 2), _at_similarity(a, 0.31, 2)]
            _add_conversation(con, name, "chatgpt", name, [*_near(a, 2, 0.02, rng), *_near(b, 2, 0.02, rng), *strays])
        con.commit()
    _run(capsys, "scope-set", "--owner", "alice", "--origin", "chatgpt")
    _run(capsys, "scope-topics", "--owner", "alice", "--topics", 2)
    proposal = json.loads(deploy._proposal_path("alice").read_text())
    drop = next(t["id"] for t in proposal["topics"] if np.array(t["centroid"]) @ b > np.array(t["centroid"]) @ a)
    _run(capsys, "scope-topics-set", "--owner", "alice", "--drop", drop)
    return clean_store


def _of(resolved, *units):
    return {s: why for s, why in _reasons(resolved.verdicts).items() if s.rpartition("@")[0] in units}


def test_one_decision_settles_every_leftover_segment_of_a_conversation_and_leaves_its_other_segments_as_they_were(
    mixed_conversations, capsys
):
    before = _of(_in_scope(mixed_conversations), "mixed-in", "mixed-out")
    assert before == {
        "mixed-in@2": deploy.BY_TOPIC, "mixed-in@4": deploy.LEFTOVER, "mixed-in@6": deploy.LEFTOVER,
        "mixed-out@2": deploy.BY_TOPIC, "mixed-out@4": deploy.LEFTOVER, "mixed-out@6": deploy.LEFTOVER,
    }

    _run(capsys, "scope-decide", "--owner", "alice", "--include-leftovers", "mixed-in", "--exclude-leftovers", "mixed-out")

    assert _of(_in_scope(mixed_conversations), "mixed-in", "mixed-out") == {
        "mixed-in@2": deploy.BY_TOPIC,  # the dropped topic still applies, which a whole-conversation decision would override
        "mixed-out@2": deploy.BY_TOPIC, "mixed-out@4": deploy.BY_DECISION, "mixed-out@6": deploy.BY_DECISION,
    }
    scope = deploy._load_scope("alice")
    assert scope["conversation_decisions"] == {}
    assert scope["segment_decisions"] == {
        "mixed-in@4": "include", "mixed-in@6": "include", "mixed-out@4": "exclude", "mixed-out@6": "exclude",
    }


def test_deciding_the_leftovers_of_a_conversation_with_none_is_refused(mixed_conversations):
    with pytest.raises(SystemExit, match="a-0"):
        deploy.main(["scope-decide", "--owner", "alice", "--include-leftovers", "a-0"])
    assert deploy._load_scope("alice")["segment_decisions"] == {}


def test_the_leftover_list_shows_one_segment_per_conversation_unless_asked_for_all(mixed_conversations, capsys):
    default = _run(capsys, "scope-leftovers", "--owner", "alice")
    assert sorted(i["segment"].rpartition("@")[0] for i in default["items"]) == ["mixed-in", "mixed-out"]

    everything = _run(capsys, "scope-leftovers", "--owner", "alice", "--all")
    assert sorted(i["segment"] for i in everything["items"]) == [
        "mixed-in@4", "mixed-in@6", "mixed-out@4", "mixed-out@6",
    ]
    assert everything["shown"] == everything["leftovers"]["segments"] == 4


def test_a_keyword_inside_one_segment_removes_that_segment_and_one_in_the_title_removes_the_conversation(
    clean_store, segmented, capsys
):
    a = _two_centres()[0]
    rng = np.random.default_rng(11)
    with clean_store.connect_pg() as con:
        _add_conversation(
            con, "long", "chatgpt", "Long session", _near(a, 20, 0.02, rng), words={7: "mentions a zebra once"}
        )
        _add_conversation(con, "titled", "chatgpt", "Zebra facts", _near(a, 2, 0.02, rng))
        _add_conversation(con, "clean", "chatgpt", "Plain notes", _near(a, 2, 0.02, rng))
        con.commit()
    _run(capsys, "scope-set", "--owner", "alice", "--origin", "chatgpt", "--deny", "zebra")
    _run(capsys, "scope-topics", "--owner", "alice", "--topics", 1)
    _run(capsys, "scope-topics-set", "--owner", "alice")

    resolved = _in_scope(clean_store)

    assert _reasons(resolved.verdicts) == {"long@5": deploy.BY_KEYWORD}
    assert resolved.kept_ranges["long"] == [(0, 4), (10, END)]
    assert "titled" not in resolved.in_scope and "clean" in resolved.in_scope
    assert resolved.candidates.keyword_denied == {"titled"}


def test_the_keyword_dry_run_reports_segments_and_text_instead_of_whole_conversations(clean_store, segmented, capsys):
    a = _two_centres()[0]
    rng = np.random.default_rng(12)
    with clean_store.connect_pg() as con:
        _add_conversation(
            con, "long", "chatgpt", "Long session", _near(a, 20, 0.02, rng), words={7: "mentions a zebra once"}
        )
        con.commit()
    _run(capsys, "scope-set", "--owner", "alice", "--origin", "chatgpt")

    report = _run(capsys, "scope-test-deny", "--owner", "alice", "--keyword", "zebra")["keywords"][0]

    assert report["segments_removed"] == 1
    assert report["conversations_removed_whole"] == 0
    assert report["text_removed"]["chars"] == SEGMENT_MESSAGES * CHUNK_CHARS
    assert report["text_removed"]["share"] == 0.25
    assert [row["position"] for row in report["sample"]] == ["segment 2 of 4, messages 5-9"]
    assert "zebra" in report["sample"][0]["window"]


def test_push_refuses_a_topic_decision_saved_per_conversation_and_says_to_group_again(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    old = {"id": 1, "conversations": 12, "approved": True, "threshold": 0.5, "centroid": [1.0, 0.0], "sample_titles": []}
    deploy._write_private_json(
        deploy._scope_path("alice"),
        {"origins": ["chatgpt"], "path_prefixes": [], "topics": [old], "conversation_decisions": {"u": "include"}},
    )

    for refused in (deploy.cmd_push, deploy.cmd_scope_leftovers):
        with pytest.raises(SystemExit, match="scope-topics"):
            refused(deploy.argparse.Namespace(owner="alice"))

    assert deploy._load_scope("alice")["segment_decisions"] == {}  # an old scope file still loads


GROUP_SIZES = {"work": 12, "hobby": 10, "travel": 8}


@pytest.fixture
def vector_store(clean_store, pg_test_db):
    """Conversations whose chunk vectors sit around one centre per group: work (in a work directory), hobby and travel."""
    rng = np.random.default_rng(3)
    centres = scope_topics.unit_vector(rng.normal(size=(len(GROUP_SIZES), pg_test_db.DENSE_DIM)))
    with clean_store.connect_pg() as con:
        for centre, (group, size) in zip(centres, GROUP_SIZES.items()):
            for n in range(size):
                vectors = _near(centre, 2, 0.02, rng)
                if group == "work":
                    _add_conversation(con, f"{group}-{n}", "claude_code", f"work note {n}", vectors, cwd="/Users/example/work/app")
                else:
                    _add_conversation(con, f"{group}-{n}", "chatgpt", f"{group} note {n}", vectors)
        con.commit()
    return {"centres": dict(zip(GROUP_SIZES, centres)), "rng": rng}


def test_topics_end_to_end_group_decide_hold_leftovers_and_settle_them(vector_store, capsys):
    import clync

    centres, rng = vector_store["centres"], vector_store["rng"]
    dim = len(centres["work"])
    with clync.connect_pg() as con:  # insights follow the messages they cite
        for insight, sources in {
            "insight-hobby": ["hobby-0"],
            "insight-travel": ["travel-0", "work-0"],
            "insight-mixed": ["travel-1", "hobby-1"],
        }.items():
            _add_unit(con, insight, "dream", insight)
            for src in sources:
                con.execute("INSERT INTO dream_evidence VALUES (%s, %s, %s, 'q')", (insight, src, f"{src}#0"))
        con.commit()
    _run(capsys, "scope-set", *SCOPE_FLAGS)
    with pytest.raises(SystemExit, match="scope-topics"):
        deploy.main(["push", "--owner", "alice"])
    scope_file = deploy._scope_path("alice").read_bytes()

    proposal = _run(capsys, "scope-topics", "--owner", "alice", "--topics", 3, "--sample", 4)

    assert [t["conversations"] for t in proposal["topics"]] == [12, 10, 8]
    assert [t["text"]["share"] for t in proposal["topics"]] == [0.4, 0.333, 0.267]
    for topic, group in zip(proposal["topics"], GROUP_SIZES):
        assert {s["title"].split()[0] for s in topic["sample"]} == {group}
        assert len(topic["sample"]) <= 4
        assert len({s["segment"] for s in topic["sample"]}) == len(topic["sample"])
        assert all(s["excerpt"].startswith(f"{group}-") for s in topic["sample"])
    assert proposal["topics"][0]["by_origin_text_share"] == {"claude_code": 1.0}
    assert deploy._scope_path("alice").read_bytes() == scope_file  # a proposal changes nothing

    _run(capsys, "scope-topics-set", "--owner", "alice", "--drop", 2)  # the hobby topic

    resolved = _in_scope(clync)
    assert resolved.in_scope == (
        {f"work-{n}" for n in range(12)} | {f"travel-{n}" for n in range(8)} | {"insight-travel"}
    )
    assert Counter(_reasons(resolved.verdicts).values()) == {deploy.BY_TOPIC: 10}

    with clync.connect_pg() as con:
        _add_conversation(con, "new-near", "chatgpt", "travel note new", _near(centres["travel"], 2, 0.005, rng))
        _add_conversation(con, "new-far", "chatgpt", "something else", [_random_unit(5, dim)])
        _add_unit(con, "new-unindexed", "chatgpt", "not indexed yet", ["hi"])
        con.commit()

    leftovers = _run(capsys, "scope-leftovers", "--owner", "alice")
    assert [item["unit_id"] for item in leftovers["items"]] == ["new-far", "new-unindexed"]
    assert leftovers["leftovers"]["segments"] == 2
    assert "new-near" in _in_scope(clync).in_scope and "new-far" not in _in_scope(clync).in_scope

    _run(capsys, "scope-decide", "--owner", "alice", "--include", "new-far@0", "--exclude", "new-near")
    decided = _in_scope(clync).in_scope
    assert "new-far" in decided and "new-near" not in decided and "new-unindexed" not in decided
    with pytest.raises(SystemExit, match="no-such-conversation"):
        deploy.main(["scope-decide", "--owner", "alice", "--include", "no-such-conversation"])
    with pytest.raises(SystemExit, match="new-far@7"):
        deploy.main(["scope-decide", "--owner", "alice", "--include", "new-far@7"])

    saved = deploy._load_scope("alice")
    _run(capsys, "scope-topics", "--owner", "alice", "--topics", 2)  # a new proposal: the saved decision stays
    _run(capsys, "scope-set", *SCOPE_FLAGS, "--deny", "unrelated-word")  # new allow-lists keep the review work
    kept = deploy._load_scope("alice")
    for review in ("topics", "conversation_decisions", "segment_decisions"):
        assert kept[review] == saved[review]


def _store_state(con):
    return _snapshot(con), con.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id").fetchall()


def test_a_meaning_rule_is_dry_run_without_changes_then_saved_with_its_cutoff_and_excludes_at_or_above(
    vector_store, capsys, monkeypatch
):
    import clync

    travel = vector_store["centres"]["travel"]
    monkeypatch.setattr(search, "_embed", lambda texts, max_length: ([travel.tolist()], [{0: 1.0}]))
    _run(capsys, "scope-set", *SCOPE_FLAGS)
    _run(capsys, "scope-topics", "--owner", "alice", "--topics", 3)
    _run(capsys, "scope-topics-set", "--owner", "alice")  # approve every topic
    scope_file = deploy._scope_path("alice").read_bytes()
    with clync.connect_pg() as con:
        store = _store_state(con)

    report = _run(capsys, "scope-test-deny", "--owner", "alice", "--meaning", "travel plans", "--sample", 3)

    meaning = report["meanings"][0]
    assert meaning["without_vectors"] == 0
    for level in meaning["levels"]:
        assert level["at_or_above"]["segments"] == GROUP_SIZES["travel"]
        assert level["at_or_above"]["text"]["share"] == round(GROUP_SIZES["travel"] / sum(GROUP_SIZES.values()), 3)
    assert {item["title"].split()[0] for item in meaning["levels"][0]["sample"]} == {"travel"}
    assert all(item["excerpt"] for item in meaning["levels"][0]["sample"])
    assert deploy._scope_path("alice").read_bytes() == scope_file
    with clync.connect_pg() as con:
        assert _store_state(con) == store

    shown = _run(capsys, "scope-set", *SCOPE_FLAGS, "--deny-meaning", "travel plans", "0.9")
    assert shown["meaning_deny"] == [{"text": "travel plans", "cutoff": 0.9}]
    assert "vector" not in json.dumps(_run(capsys, "scope-show", "--owner", "alice"))
    assert len(deploy._load_scope("alice")["meaning_deny"][0]["vector"]) == search.DENSE_DIM

    resolved = _in_scope(clync)
    assert {s.unit_id for s, why in ((s, resolved.verdicts.get(s.id, {}).get("reason")) for s in resolved.segments) if why == deploy.BY_MEANING} == {
        f"travel-{n}" for n in range(GROUP_SIZES["travel"])
    }
    assert len(resolved.in_scope) == GROUP_SIZES["work"] + GROUP_SIZES["hobby"]
    with pytest.raises(SystemExit, match="cut-off"):
        deploy.main(["scope-set", *SCOPE_FLAGS, "--deny-meaning", "travel plans", "0"])


PUSH_USER_ARN = f"arn:aws:iam::{HOSTING_ACCOUNT}:user/clync-push-alice"


def _scheduled_job(monkeypatch, *, dream_error=None):
    """The daily job with sync, dream and the pushes replaced; returns the order they ran in and the alerts raised."""
    import dream

    calls: list[str] = []
    alerts: list[tuple[str, str]] = []

    class Con:
        def close(self):
            pass

    def run_incremental(con):
        calls.append("dream")
        if dream_error:
            raise dream_error
        return {"calls": 0, "changed": 0, "topics_touched": 0, "failed_topics": []}

    monkeypatch.setattr(deploy.clync, "ensure_cluster", lambda: None)
    monkeypatch.setattr(deploy.clync, "connect", lambda: Con())
    monkeypatch.setattr(deploy.clync, "get_meta", lambda con, key: None)
    monkeypatch.setattr(deploy.clync, "_sync_all", lambda *a, **k: calls.append("sync"))
    monkeypatch.setattr(deploy.clync, "_scheduled_share_pushes", lambda: calls.append("pushes") or 0)
    monkeypatch.setattr(deploy.clync, "notify", lambda level, title, message: alerts.append((level, title)))
    monkeypatch.setattr(dream, "run_incremental", run_incremental)
    return calls, alerts


def _job_args(*, no_dream=False):
    return deploy.argparse.Namespace(claude_profile="ClaudeProfile", chatgpt_profile="ChatGPTProfile", org=None, no_dream=no_dream)


def test_the_daily_job_pushes_the_share_after_the_sync_whether_or_not_dream_runs(monkeypatch):
    calls, _ = _scheduled_job(monkeypatch)
    assert deploy.clync.cmd_scheduled(_job_args()) == 0
    assert calls == ["sync", "dream", "pushes"]

    calls.clear()
    assert deploy.clync.cmd_scheduled(_job_args(no_dream=True)) == 0
    assert calls == ["sync", "pushes"]


def test_a_dream_failure_still_alerts_and_fails_the_job_but_only_after_the_pushes_ran(monkeypatch):
    calls, alerts = _scheduled_job(monkeypatch, dream_error=RuntimeError("dream broke"))
    with pytest.raises(RuntimeError, match="dream broke"):
        deploy.clync.cmd_scheduled(_job_args())
    assert calls == ["sync", "dream", "pushes"]
    assert [level for level, _ in alerts] == ["fail"]


def _push_identity_session(monkeypatch, caller_arn):
    """boto3 sessions whose STS says the named profile is `caller_arn`; the list records the profiles asked for."""
    asked: list[str | None] = []

    class Session:
        def __init__(self, profile_name=None, **_kw):
            asked.append(profile_name)

        def client(self, name):
            sts = type("Sts", (), {"get_caller_identity": staticmethod(lambda: {"Arn": caller_arn})})()
            return {"sts": sts}[name]

    monkeypatch.setattr(deploy.boto3, "Session", Session)
    return asked


def _deployed_owner(**extra):
    topic = {"id": 1, "segments": 3, "approved": True, "threshold": 0.5, "centroid": [1.0, 0.0]}
    deploy._write_private_json(deploy._scope_path("alice"), {"origins": ["chatgpt"], "path_prefixes": [], "topics": [topic]})
    deploy._save_state("alice", {"lambda_arn": SHARE_ARN, "region": "us-east-1", "account_id": HOSTING_ACCOUNT, **extra})


def test_the_daily_push_is_turned_on_only_for_a_profile_that_is_the_deployed_push_identity(daily_push_home, monkeypatch):
    _deployed_owner()
    with pytest.raises(SystemExit, match="--push-user-arn"):  # deployed before a push identity existed
        _daily(True)

    _deployed_owner(push_user_arn=PUSH_USER_ARN)
    _push_identity_session(monkeypatch, f"arn:aws:sts::{HOSTING_ACCOUNT}:assumed-role/Admin/alice")
    with pytest.raises(SystemExit, match="not the push identity"):
        _daily(True)
    assert deploy.clync.share_push_owners() == []

    asked = _push_identity_session(monkeypatch, PUSH_USER_ARN)
    assert _daily(True) == 0
    assert asked == ["push-alice"]
    assert deploy.clync.share_push_owners() == ["alice"]
    assert deploy._load_state("alice")["push_profile"] == "push-alice"


def test_a_scheduled_push_uses_the_push_profile_and_a_push_by_hand_uses_the_owners_own(aws_profiles):
    state = {"account_id": HOSTING_ACCOUNT, "push_profile": "push-alice"}
    scheduled = deploy.argparse.Namespace(owner="alice", profile=None, scheduled=True)
    by_hand = deploy.argparse.Namespace(owner="alice", profile=None, scheduled=False)

    assert deploy._push_profile(scheduled, state) == "push-alice"
    assert deploy._push_profile(by_hand, state) == "owner-admin"
    assert deploy._push_profile(deploy.argparse.Namespace(owner="alice", profile="other", scheduled=True), state) == "other"
    with pytest.raises(SystemExit, match="daily-push-on"):
        deploy._push_profile(scheduled, {"account_id": HOSTING_ACCOUNT})


def test_the_push_user_must_be_an_iam_user_of_the_hosting_account_and_its_id_is_read_from_iam():
    class Iam:
        def get_user(self, UserName):
            assert UserName == "clync-push-alice"
            return {"User": {"Arn": PUSH_USER_ARN, "UserId": "AIDAPUSH"}}

    assert deploy._push_user_id(Iam(), PUSH_USER_ARN, HOSTING_ACCOUNT) == "AIDAPUSH"
    with pytest.raises(SystemExit, match="hosting account"):
        deploy._push_user_id(Iam(), f"arn:aws:iam::{ASKER_ACCOUNT}:user/clync-push-alice", HOSTING_ACCOUNT)
    with pytest.raises(SystemExit, match="IAM user"):
        deploy._push_user_id(Iam(), f"arn:aws:iam::{HOSTING_ACCOUNT}:role/clync-push-alice", HOSTING_ACCOUNT)


def test_the_key_policy_lets_the_push_user_decrypt_the_owners_data_key_and_do_nothing_else():
    policy = deploy._build_kms_policy(
        HOSTING_ACCOUNT, ["AROAOWNER:alice"], f"arn:aws:iam::{HOSTING_ACCOUNT}:role/share", "AROASHARE",
        [f"arn:aws:iam::{HOSTING_ACCOUNT}:role/Admin"], "alice", PUSH_USER_ARN,
    )
    granted = [st for st in _statements(policy) if st["Principal"]["AWS"] == PUSH_USER_ARN]
    assert len(granted) == 1
    assert granted[0]["Effect"] == deploy.IAM_EFFECT_ALLOW and granted[0]["Action"] == deploy.ACTION_KMS_DECRYPT
    assert granted[0]["Condition"]["StringEquals"] == {"kms:EncryptionContext:clync_owner": "alice"}


def test_the_tamper_alert_expects_the_push_users_daily_decrypt(monkeypatch):
    import tamper_alert

    monkeypatch.setattr(tamper_alert, "WATCHED_KMS_KEY_ID", "key-1")
    monkeypatch.setattr(tamper_alert, "ALLOWED_PUSH_USER_IDS", {"AIDAPUSH"})
    decrypt = {"detail": {"eventName": "Decrypt", "requestParameters": {"keyId": "key-1"}, "userIdentity": {"principalId": "AIDAPUSH"}}}
    assert tamper_alert.lambda_handler(decrypt, None)["alerted"] is False
    decrypt["detail"]["userIdentity"]["principalId"] = "AIDAOTHER"
    assert tamper_alert.lambda_handler(decrypt, None)["alerted"] is True


def test_the_sync_report_lists_held_leftovers_and_rule_exclusions_as_possible_false_negatives_and_holds_no_conversation_text(
    mixed_conversations, capsys, monkeypatch
):
    _run(capsys, "scope-decide", "--owner", "alice", "--exclude", "a-0")  # the owner's own call: not a possible false negative
    resolved = _in_scope(mixed_conversations)
    removed = {"units": 2, "messages": 3, "chunks": 4}

    report = deploy._sync_report(resolved, removed)

    src = next(iter({u["source"] for u in resolved.candidates.units}))
    assert report["removed_from_cloud"] == removed
    assert report["leftovers_held"] == 4  # two segments in each of two conversations
    held = report["held_leftovers"]
    assert held["total"] == 4
    assert {(e["title"], e["origin"], e["unit_id"]) for e in held["listed"]} == {
        ("mixed-in", src, "mixed-in"),
        ("mixed-out", src, "mixed-out"),
    }
    assert all(e["possible_false_negative"] and e["why"] for e in held["listed"])
    excluded = {e["title"]: e for e in report["excluded_conversations"]["listed"]}
    assert set(excluded) == {"A 0"} | {f"B {n}" for n in range(12)}  # B is the dropped topic, A 0 the owner's decision
    assert excluded["A 0"]["possible_false_negative"] is False
    assert all(excluded[f"B {n}"]["possible_false_negative"] for n in range(12))
    by_class = {c["class"]: c for c in report["exclusion_classes"]}
    assert deploy.BY_DECISION in by_class and by_class[deploy.BY_DECISION]["conversations"] == 1
    topic_classes = [c for k, c in by_class.items() if k.startswith(f"{deploy.BY_TOPIC}:")]
    assert len(topic_classes) == 1 and topic_classes[0]["conversations"] == 12
    assert all(it["origin"] == src and it["unit_id"] for it in topic_classes[0]["listed"])
    assert " message " not in json.dumps(report)  # every message in the store reads "<id> message <n>"

    monkeypatch.setattr(deploy, "SYNC_REPORT_LIST_MAX", 5)
    capped = deploy._sync_report(resolved, removed)["excluded_conversations"]
    assert capped["total"] == 13 and len(capped["listed"]) == 5
    assert all(e["possible_false_negative"] for e in capped["listed"])  # the ones worth reviewing come first


def test_a_sync_is_recorded_for_the_owner_to_read_back_and_a_scheduled_one_announces_a_clickable_banner(
    mixed_conversations, capsys, monkeypatch
):
    alerts: list[tuple[str, str, str, dict]] = []
    monkeypatch.setattr(
        deploy.clync, "notify", lambda level, title, message, **kw: alerts.append((level, title, message, kw))
    )
    resolved = _in_scope(mixed_conversations)
    src = next(iter({u["source"] for u in resolved.candidates.units}))
    nothing_removed = {"units": 0, "messages": 0, "chunks": 0}
    stale_txt = deploy.DATA_HOME / "share_last_sync_alice.txt"
    stale_txt.write_text("old")

    deploy._record_sync("alice", resolved, nothing_removed, announce=False)
    assert alerts == []
    assert not stale_txt.exists()
    deploy._record_sync("alice", resolved, nothing_removed, announce=True)
    [(_, title, message, kw)] = alerts
    assert "alice" in title and str(len(resolved.in_scope)) in kw.get("subtitle", "")
    report_path = Path(kw["open_path"])
    assert str(deploy.ROOT) not in message and report_path == deploy._sync_report_md_path("alice") and report_path.exists()

    capsys.readouterr()
    assert deploy.main(["sync-report", "--owner", "alice"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any("mixed-in" in ln and src in ln and deploy.SYNC_REPORT_FN_TAG in ln for ln in lines)
    assert any("b-0" in ln and src in ln for ln in lines)
    with pytest.raises(SystemExit, match="bob"):
        deploy.main(["sync-report", "--owner", "bob"])


def test_notify_opens_a_modal_dialog_only_on_failure(tmp_path, monkeypatch):
    scripts: list[str] = []
    monkeypatch.setattr(deploy.clync, "NOTIFIER_APP", tmp_path / "missing.app")
    monkeypatch.setattr(deploy.clync, "_osa", scripts.append)

    deploy.clync.notify(deploy.clync.NOTIFY_OK, "synced", "all good")
    assert len(scripts) == 1
    deploy.clync.notify(deploy.clync.NOTIFY_WARN, "held", "2 leftovers")
    assert len(scripts) == 2
    deploy.clync.notify(deploy.clync.NOTIFY_FAIL, "failed", "boom")
    assert len(scripts) == 4


def test_initial_bulk_push_drops_hnsw_even_without_full_flag():
    assert deploy._should_drop_hnsw(full=False, limit_units=None, pushed_units={}, pending_count=247) is True
    assert deploy._should_drop_hnsw(full=False, limit_units=None, pushed_units={"u1": "t"}, pending_count=247) is False
    assert deploy._should_drop_hnsw(full=True, limit_units=None, pushed_units={"u1": "t"}, pending_count=247) is True
    assert deploy._should_drop_hnsw(full=False, limit_units=10, pushed_units={}, pending_count=247) is False
    assert deploy._should_drop_hnsw(full=False, limit_units=None, pushed_units={}, pending_count=50) is False


def test_a_failed_scheduled_push_does_not_announce_sync_ok(mixed_conversations, monkeypatch):
    alerts: list[tuple[str, str, str, dict]] = []
    monkeypatch.setattr(
        deploy.clync, "notify", lambda level, title, message, **kw: alerts.append((level, title, message, kw))
    )
    deploy._save_state(
        "alice",
        {
            "lambda_arn": SHARE_ARN,
            "region": "us-east-1",
            "account_id": HOSTING_ACCOUNT,
            "push_profile": "push-alice",
            "kms_key_arn": f"arn:aws:kms:us-east-1:{HOSTING_ACCOUNT}:key/k1",
            "data_key_ct_b64": "AAAA",
            "staging_bucket": "bkt",
        },
    )

    class BrokenSession:
        def __init__(self, **_kw):
            pass

        def client(self, _name):
            raise RuntimeError("kms unreachable")

    monkeypatch.setattr(deploy.boto3, "Session", BrokenSession)
    args = deploy.argparse.Namespace(
        owner="alice",
        profile=None,
        scheduled=True,
        full=False,
        limit_units=None,
        include_dream=False,
        batch_records=500,
        units_per_wave=50,
        concurrency=1,
    )
    with pytest.raises(RuntimeError, match="kms unreachable"):
        deploy.cmd_push(args)
    assert alerts == []
    assert not deploy._sync_report_path("alice").exists()


def test_a_push_while_the_database_is_stopped_warns_and_exits_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "DATA_HOME", tmp_path)
    alerts: list[tuple[str, str, str]] = []
    monkeypatch.setattr(deploy.clync, "notify", lambda level, title, message: alerts.append((level, title, message)))

    def stopped(_args):
        raise clync_share_client.ShareDatabaseUnavailable("database cluster example-cluster is stopped")

    monkeypatch.setattr(deploy, "cmd_push", stopped)

    assert deploy.main(["push", "--owner", "alice", "--scheduled"]) == 0
    [(level, title, message)] = alerts
    assert level == deploy.clync.NOTIFY_WARN and "alice" in title and "stopped" in message

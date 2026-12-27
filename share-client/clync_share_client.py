"""Lightweight IAM-authenticated client & host-wide HTTP MCP relay for clync-share Lambdas.

Zero PyTorch or Postgres dependencies — usable standalone via `uvx` by teammates
without `clync` installed, and imported directly by `clync` for unified local +
cloud MCP access.
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

LAMBDA_ARN_RE = re.compile(
    r"^arn:aws[a-z-]*:lambda:(?P<region>[a-z0-9-]+):(?P<account>\d{12}):function:(?P<name>[A-Za-z0-9-_]+)(?::(?P<qualifier>[A-Za-z0-9-_$]+))?$"
)
ROLE_ARN_RE = re.compile(r"^arn:aws[a-z-]*:iam::(?P<account>\d{12}):role/(?P<role>.+)$")
ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
SHARES_FILENAME = "shares.json"
MCP_SERVER_NAME = "clync-share"
PUBLIC_REPO_URL = "git+https://github.com/joy13975/clync#subdirectory=share-client"
LOOPBACK = "127.0.0.1"
SHARE_PORT = int(os.environ.get("CLYNC_SHARE_PORT", "54331"))
# A reader finds shares by listing the db-proxy Lambdas in its own account; `deploy-data` writes these.
DBPROXY_NAME_PREFIX = "clync-share-dbproxy-"
SHARE_OWNER_TAG = "Owner"
SHARE_ARN_TAG = "ClyncShareArn"


def loopback_http(port: int) -> dict[str, Any]:
    """FastMCP settings for a host-wide server. Loopback binding makes FastMCP validate Host and
    Origin against loopback names. Stateless, so a restart leaves no client session to lose."""
    return {"host": LOOPBACK, "port": port, "stateless_http": True}


def mcp_url(port: int) -> str:
    return f"http://{LOOPBACK}:{port}/mcp"


def data_home() -> Path:
    return Path(os.environ.get("CLYNC_DATA_HOME", Path.home() / ".local/share/clync"))


def shares_path() -> Path:
    return data_home() / SHARES_FILENAME


def parse_lambda_arn(arn: str) -> dict[str, str]:
    match = LAMBDA_ARN_RE.match(arn.strip())
    if not match:
        raise ValueError(
            f"invalid Lambda ARN {arn!r}: expected arn:aws:lambda:<region>:<account>:function:<name>"
        )
    return {
        "arn": arn.strip(),
        "region": match.group("region"),
        "account": match.group("account"),
        "function_name": match.group("name"),
        "qualifier": match.group("qualifier") or "",
    }


def default_alias_for(function_name: str, owner: str | None = None) -> str:
    raw = (owner or function_name).lower()
    if raw.startswith("clync-share-"):
        raw = raw[len("clync-share-") :]
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-_")
    return cleaned[:32] or "share"


def validate_alias(alias: str) -> str:
    if not ALIAS_RE.match(alias):
        raise ValueError(f"invalid alias {alias!r}: must match {ALIAS_RE.pattern}")
    return alias


def load_shares() -> dict[str, Any]:
    path = shares_path()
    if not path.exists():
        return {"default_owner": None, "endpoints": {}}
    data = json.loads(path.read_text())
    data.setdefault("default_owner", None)
    data.setdefault("endpoints", {})
    return data


def save_shares(data: dict[str, Any]) -> None:
    path = shares_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def build_sts_proof(region: str, profile: str | None = None) -> dict[str, Any]:
    """Build a short-lived SigV4-signed sts:GetCallerIdentity request for Lambda verification."""
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    session = boto3.Session(profile_name=profile, region_name=region)
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError(
            f"no AWS credentials found (profile={profile!r}, region={region!r})"
        )
    frozen = creds.get_frozen_credentials()
    host = f"sts.{region}.amazonaws.com"
    url = f"https://{host}/?Action=GetCallerIdentity&Version=2011-06-15"
    req = AWSRequest(method="GET", url=url, headers={"Host": host})
    SigV4Auth(frozen, "sts", region).add_auth(req)
    return {"url": url, "headers": dict(req.headers.items()), "region": region}


class ShareDatabaseUnavailable(RuntimeError):
    """The share's database cluster is stopped or starting; nothing can be read or pushed until it is back."""


def invoke_share_lambda(
    lambda_arn: str,
    action: str,
    params: dict[str, Any] | None = None,
    *,
    profile: str | None = None,
    region: str | None = None,
    read_timeout: int = 120,
) -> dict[str, Any]:
    """Invoke a clync-share Lambda with a fresh SigV4 STS caller proof; never retried, since a retry replays the same proof."""
    import boto3
    from botocore.config import Config

    parsed = parse_lambda_arn(lambda_arn)
    use_region = region or parsed["region"]
    session = boto3.Session(profile_name=profile, region_name=use_region)
    client = session.client(
        "lambda",
        config=Config(read_timeout=max(60, int(read_timeout)), retries={"max_attempts": 0}),
    )
    payload = {
        "action": action,
        "params": params or {},
        "auth": build_sts_proof(use_region, profile=profile),
    }
    resp = client.invoke(
        FunctionName=parsed["arn"],
        InvocationType="RequestResponse",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    raw = resp["Payload"].read().decode("utf-8")
    if resp.get("FunctionError"):
        error = json.loads(raw)
        if error.get("errorType") == "DatabaseUnavailable":
            raise ShareDatabaseUnavailable(f"clync-share database unavailable: {error['errorMessage']}")
        raise RuntimeError(f"clync-share Lambda error ({resp['FunctionError']}): {raw}")
    data = json.loads(raw)
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"clync-share rejected {action!r}: {data['error']}")
    return data


def _profile_priority(name: str, role_hint: str) -> tuple[int, str]:
    """Rank matching AWS profiles for clync-share: PowerUser first, Admin second, ReadOnly last."""
    text = f"{name} {role_hint}".lower()
    if "readonly" in text:
        return (3, name)
    if "poweruser" in text:
        return (0, name)
    if "admin" in text:
        return (1, name)
    return (2, name)


def list_profiles_for_account(account_id: str, config_path: Path | None = None) -> list[str]:
    """Return AWS CLI profiles configured for `account_id`, ordered by invoke suitability."""
    cfg_file = config_path or Path(os.environ.get("AWS_CONFIG_FILE", Path.home() / ".aws/config"))
    if not cfg_file.exists():
        return []
    parser = configparser.RawConfigParser()
    parser.read(cfg_file)
    matches: list[tuple[tuple[int, str], str]] = []
    for section in parser.sections():
        if section == "default":
            prof_name = "default"
        elif section.startswith("profile "):
            prof_name = section[len("profile ") :].strip()
        else:
            continue
        if not prof_name:
            continue
        sso_acct = parser.get(section, "sso_account_id", fallback="").strip()
        role_arn = parser.get(section, "role_arn", fallback="").strip()
        role_match = ROLE_ARN_RE.match(role_arn)
        acct = sso_acct or (role_match.group("account") if role_match else "")
        if acct != account_id:
            continue
        role_hint = parser.get(section, "sso_role_name", fallback="") or (
            role_match.group("role") if role_match else ""
        )
        matches.append((_profile_priority(prof_name, role_hint), prof_name))
    matches.sort(key=lambda item: item[0])
    return [name for _, name in matches]


def resolve_profile_for_account(account_id: str, config_path: Path | None = None) -> str | None:
    profiles = list_profiles_for_account(account_id, config_path=config_path)
    return profiles[0] if profiles else None


class ShareRefused(RuntimeError):
    """The share turned the caller away: its account or role may not ask it."""


def _is_authz_denial(exc: Exception) -> bool:
    msg = str(exc)
    return "AccessDeniedException" in msg or "not authorized" in msg or "rejected 'handshake'" in msg


def _candidate_profiles(profile: str | None, caller_account: str | None, lambda_account: str) -> list[str | None]:
    """The AWS profiles to try, in order: the explicit one, else those of `caller_account`, else `AWS_PROFILE`,
    else those of the Lambda's own account."""
    if profile:
        return [profile]
    if caller_account:
        candidates = list_profiles_for_account(caller_account)
        if not candidates:
            raise RuntimeError(f"no AWS profile in ~/.aws/config for caller account {caller_account}")
        return list(candidates)
    if os.environ.get("AWS_PROFILE"):
        return [os.environ["AWS_PROFILE"]]
    return list_profiles_for_account(lambda_account) or [None]


def _handshake(
    parsed: dict[str, str], candidates: list[str | None], *, auto_profile: bool
) -> tuple[dict[str, Any], str | None]:
    """Handshake with the share through the first candidate profile it accepts; returns the reply and that profile.

    Only an authorization refusal moves on to the next profile; expired SSO or network errors raise at once.
    A refusal by the last profile raises `ShareRefused`.
    """
    for idx, cand in enumerate(candidates):
        try:
            return invoke_share_lambda(parsed["arn"], "handshake", {}, profile=cand, region=parsed["region"]), cand
        except Exception as exc:
            denied = _is_authz_denial(exc)
            if denied and idx < len(candidates) - 1:
                continue
            hint = f" (using auto-detected AWS profile {cand!r})" if (auto_profile and cand) else ""
            raise (ShareRefused if denied else RuntimeError)(f"clync-share connect failed{hint}: {exc}") from exc
    raise AssertionError("no candidate profile")  # `candidates` is never empty


def connect_endpoint(
    lambda_arn: str,
    *,
    alias: str | None = None,
    profile: str | None = None,
    caller_account: str | None = None,
    set_default: bool = False,
) -> dict[str, Any]:
    """Verify IAM access via handshake and persist endpoint to shares.json.

    Without `profile`, picks a matching AWS profile from `~/.aws/config` for
    `caller_account` (the account the caller signs in from, which differs from the
    Lambda's account for teammates), else for the Lambda ARN's account, unless
    `AWS_PROFILE` is set.
    """
    parsed = parse_lambda_arn(lambda_arn)
    candidates = _candidate_profiles(profile, caller_account, parsed["account"])
    info, chosen_profile = _handshake(parsed, candidates, auto_profile=not profile)

    resolved_alias = validate_alias(alias or default_alias_for(parsed["function_name"], info.get("owner")))
    entry = {
        "alias": resolved_alias,
        "arn": parsed["arn"],
        "region": parsed["region"],
        "profile": chosen_profile,
        "owner": info.get("owner", resolved_alias),
        "modes": info.get("modes", []),
        "tools": info.get("tools", []),
        "caller_arn": info.get("caller_arn"),
    }
    cfg = load_shares()
    cfg["endpoints"][resolved_alias] = entry
    if set_default:
        if "owner" not in entry["modes"]:
            raise RuntimeError(
                f"cannot set {resolved_alias!r} as default owner store: caller only has modes {entry['modes']}"
            )
        cfg["default_owner"] = resolved_alias
    save_shares(cfg)
    return entry


def _share_row(lam, fn: dict[str, Any], candidates: list[str | None], *, auto_profile: bool) -> dict[str, Any]:
    """One db-proxy function as a share row: its owner and share ARN, and what asking the share said."""
    tags = lam.list_tags(Resource=fn["FunctionArn"])["Tags"]
    row: dict[str, Any] = {
        "proxy": fn["FunctionName"],
        "owner": tags.get(SHARE_OWNER_TAG),
        "arn": tags.get(SHARE_ARN_TAG),
        "profile": None,
        "last_push_at": None,
        "detail": "",
    }
    missing = [k for k in (SHARE_OWNER_TAG, SHARE_ARN_TAG) if not tags.get(k)]
    if missing:
        detail = f"no {', '.join(missing)} tag; the data account's administrator must run deploy-data again"
        return {**row, "status": "unusable", "detail": detail}
    try:
        parsed = parse_lambda_arn(row["arn"])
    except ValueError as exc:
        return {**row, "status": "unusable", "detail": str(exc)}
    try:
        info, chosen = _handshake(parsed, candidates, auto_profile=auto_profile)
    except ShareRefused as exc:
        return {**row, "status": "refused", "detail": str(exc)}
    # a share deployed before it reported push times has no such field
    return {**row, "status": "available", "profile": chosen, "last_push_at": info.get("last_push_at", "unknown")}


def list_available_shares(
    caller_account: str, *, profile: str | None = None, region: str | None = None
) -> list[dict[str, Any]]:
    """Every share whose db-proxy Lambda `caller_account` can see, ordered by proxy name.

    Lists the proxy Lambdas in the caller account (needs only `lambda:ListFunctions` and `lambda:ListTags`)
    and asks each share for its last push. `status` is "available", "refused" (the share does not allow
    this caller) or "unusable" (a proxy without the tags that name its share). The region is `region`,
    else the profile's configured one.
    """
    import boto3

    candidates = _candidate_profiles(profile, caller_account, caller_account)
    session = boto3.Session(profile_name=candidates[0], region_name=region)
    if not session.region_name:
        raise RuntimeError(f"no AWS region: pass --region or configure one for profile {candidates[0]!r}")
    lam = session.client("lambda")
    proxies = [
        fn
        for page in lam.get_paginator("list_functions").paginate()
        for fn in page["Functions"]
        if fn["FunctionName"].startswith(DBPROXY_NAME_PREFIX)
    ]
    return [
        _share_row(lam, fn, candidates, auto_profile=not profile)
        for fn in sorted(proxies, key=lambda f: f["FunctionName"])
    ]


def format_available(rows: list[dict[str, Any]]) -> str:
    lines = []
    for r in rows:
        if r["status"] == "unusable":
            lines.append(f"- {r['proxy']}: UNUSABLE, {r['detail']}")
        elif r["status"] == "refused":
            lines.append(f"- {r['owner']}: {r['arn']}  REFUSED, you may not ask this share ({r['detail']})")
        else:
            lines.append(f"- {r['owner']}: {r['arn']}  last push: {r['last_push_at'] or 'never pushed'}")
    return "\n".join(lines) or "No clync shares found."


def connect_all_shares(
    caller_account: str, *, profile: str | None = None, region: str | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Connect every available share of `caller_account`; returns (connected entries, rows not connected)."""
    rows = list_available_shares(caller_account, profile=profile, region=region)
    if not rows:
        raise RuntimeError(f"no clync share found in AWS account {caller_account}")
    connected = [
        connect_endpoint(r["arn"], profile=r["profile"], caller_account=caller_account)
        for r in rows
        if r["status"] == "available"
    ]
    return connected, [r for r in rows if r["status"] != "available"]


def add_connect_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("lambda_arn", nargs="?", help="Lambda function ARN (arn:aws:lambda:<region>:<account>:function:<name>)")
    p.add_argument("--all", action="store_true", help="connect every share the --caller-account can see, instead of one ARN")
    p.add_argument("--as", dest="alias", help="short alias for this endpoint (default: derived from owner/function)")
    p.add_argument("--profile", help="AWS profile to use when invoking this endpoint")
    p.add_argument("--caller-account", help="12-digit AWS account whose local profile calls this endpoint "
                   "(default: the Lambda ARN's own account; required with --all)")
    p.add_argument("--region", help="with --all: region to list shares in (default: the profile's configured region)")
    p.add_argument("--default", dest="set_default", action="store_true",
                   help="set as default owner cloud store (requires owner mode)")


def add_available_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--caller-account", required=True, help="12-digit AWS account whose profile lists and asks the shares")
    p.add_argument("--profile", help="AWS profile to use instead of the one found for the account")
    p.add_argument("--region", help="region to list shares in (default: the profile's configured region)")


def run_available(args: argparse.Namespace) -> str:
    return format_available(list_available_shares(args.caller_account, profile=args.profile, region=args.region))


def run_connect(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Connect the one ARN or, with --all, every share of the caller account; returns (connected, skipped rows)."""
    if args.all == bool(args.lambda_arn):
        raise SystemExit("pass one Lambda ARN or --all, not both and not neither")
    if args.all:
        if not args.caller_account:
            raise SystemExit("--all needs --caller-account: the account to list shares from")
        if args.alias or args.set_default:
            raise SystemExit("--as and --default name one share, so they cannot go with --all")
        return connect_all_shares(args.caller_account, profile=args.profile, region=args.region)
    if args.region:
        raise SystemExit("--region applies to --all only; a Lambda ARN names its own region")
    entry = connect_endpoint(
        args.lambda_arn,
        alias=args.alias,
        profile=args.profile,
        caller_account=args.caller_account,
        set_default=args.set_default,
    )
    return [entry], []


def format_connect_result(connected: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> str:
    lines = []
    for entry in connected:
        lines += [
            f"Connected {entry['alias']} ({entry['owner']}) -> {entry['arn']}",
            f"  modes  : {', '.join(entry['modes'])}",
            f"  profile: {entry['profile'] or '(default AWS credentials)'}",
            f"  caller : {entry['caller_arn']}",
        ]
    if skipped:
        lines += ["Not connected:", format_available(skipped)]
    lines.append(f"  config : {shares_path()}")
    return "\n".join(lines)


def disconnect_endpoint(alias: str) -> bool:
    cfg = load_shares()
    removed = cfg["endpoints"].pop(alias, None) is not None
    if cfg.get("default_owner") == alias:
        cfg["default_owner"] = None
    if removed:
        save_shares(cfg)
    return removed


def _register_claude_mcp() -> bool:
    claude = shutil.which("claude")
    if not claude:
        return False
    subprocess.run([claude, "mcp", "remove", "--scope", "user", MCP_SERVER_NAME],
                   capture_output=True, text=True, check=False)
    res = subprocess.run(
        [claude, "mcp", "add", "--scope", "user", "--transport", "http",
         MCP_SERVER_NAME, mcp_url(SHARE_PORT)],
        capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"`claude mcp add` failed: {res.stderr.strip()}")
    return True


def _format_ask_response(owner: str, data: dict[str, Any]) -> str:
    lines = [data.get("answer", "").strip()]
    citations = data.get("citations") or []
    if citations:
        lines.append("\nSources:")
        for c in citations:
            facts = [c.get("provenance"), c.get("source_type"), c.get("date")]
            lines.append(f"- [{c['handle']}] " + ", ".join(f for f in facts if f))
    return "\n".join(lines).strip()


def register_share_tools(
    mcp_app,
    *,
    endpoints: dict[str, dict[str, Any]] | None = None,
    include_owner_tools: bool = True,
) -> list[str]:
    """Attach MCP tools for every configured clync-share endpoint onto `mcp_app`."""
    cfg = load_shares()
    eps = endpoints if endpoints is not None else cfg.get("endpoints", {})
    registered: list[str] = []

    def _add_ask_tool(alias: str, ep: dict[str, Any]) -> None:
        owner = ep.get("owner", alias)
        tool_name = f"ask_{alias.replace('-', '_')}"

        def _ask(question: str, context: str = "", limit: int = 8) -> str:
            payload: dict[str, Any] = {"question": question, "limit": limit}
            if context and context.strip():
                payload["context"] = context.strip()
            res = invoke_share_lambda(
                ep["arn"],
                "ask",
                payload,
                profile=ep.get("profile"),
                region=ep.get("region"),
            )
            return _format_ask_response(owner, res)

        _ask.__name__ = tool_name
        _ask.__doc__ = (
            f"Ask what {owner} would say or decide, inferred from {owner}'s past decisions in "
            f"{owner}'s shared work archive. When the user references a PR, diff, issue, Slack thread, "
            f"file, or design doc ('this PR', a URL, local changes), gather the relevant summary/diff/excerpt "
            f"first and pass it in `context` — the remote share cannot read your local repo or private URLs. "
            f"Returns {owner}'s call, the reasons, the past decisions it rests on, and a one-line basis; "
            f"each source names its provenance. Present it as '{owner} would ...' in its own structure. "
            f"Its Basis line already says what the call rests on, so add no disclaimer of your own (not "
            f"'inferred', 'not a live statement', 'likely', or anything about records or source handles), "
            f"and attribute nothing to {owner} that the answer does not contain."
        )
        mcp_app.add_tool(_ask)
        registered.append(tool_name)

    owner_eps: dict[str, dict[str, Any]] = {}
    for alias, ep in sorted(eps.items()):
        modes = ep.get("modes") or ["ask"]
        if "ask" in modes:
            _add_ask_tool(alias, ep)
        if include_owner_tools and "owner" in modes:
            owner_eps[alias] = ep

    if include_owner_tools and owner_eps:
        default_alias = cfg.get("default_owner") or next(iter(owner_eps))

        def _pick_owner(alias: str | None) -> dict[str, Any]:
            chosen = alias or default_alias
            if chosen not in owner_eps:
                raise ValueError(f"unknown owner endpoint {chosen!r}; configured: {sorted(owner_eps)}")
            return owner_eps[chosen]

        def resolve_citation(handle: str, alias: str | None = None) -> str:
            """Resolve an opaque `clync-<owner>-<rand>` citation handle back to raw transcript turns (owner only)."""
            target = None
            if alias:
                target = _pick_owner(alias)
            else:
                for ep in owner_eps.values():
                    if handle.startswith(f"clync-{ep.get('owner', ep['alias'])}-"):
                        target = ep
                        break
                target = target or _pick_owner(None)
            res = invoke_share_lambda(
                target["arn"],
                "resolve_citation",
                {"handle": handle},
                profile=target.get("profile"),
                region=target.get("region"),
            )
            return res.get("text", json.dumps(res, indent=2))

        def cloud_search_history(
            query: str,
            limit: int = 10,
            alias: str | None = None,
        ) -> str:
            """Search the owner's encrypted cloud clync archive (insights + raw transcripts)."""
            ep = _pick_owner(alias)
            res = invoke_share_lambda(
                ep["arn"],
                "search_history",
                {"query": query, "limit": limit},
                profile=ep.get("profile"),
                region=ep.get("region"),
            )
            return res.get("text", "")

        def cloud_search_transcripts(
            query: str,
            source: str = "all",
            repo: str | None = None,
            sender: str | None = None,
            limit: int = 10,
            per_unit: int = 1,
            alias: str | None = None,
        ) -> str:
            """Search the owner's encrypted cloud raw transcripts with facets."""
            ep = _pick_owner(alias)
            res = invoke_share_lambda(
                ep["arn"],
                "search_transcripts",
                {
                    "query": query,
                    "source": source,
                    "repo": repo,
                    "sender": sender,
                    "limit": limit,
                    "per_unit": per_unit,
                },
                profile=ep.get("profile"),
                region=ep.get("region"),
            )
            return res.get("text", "")

        def cloud_get_conversation(
            uuid: str,
            from_idx: int | None = None,
            to_idx: int | None = None,
            sender: str | None = None,
            alias: str | None = None,
        ) -> str:
            """Read decrypted turns from a conversation in the owner's cloud archive."""
            ep = _pick_owner(alias)
            res = invoke_share_lambda(
                ep["arn"],
                "get_conversation",
                {"uuid": uuid, "from_idx": from_idx, "to_idx": to_idx, "sender": sender},
                profile=ep.get("profile"),
                region=ep.get("region"),
            )
            return res.get("text", "")

        for fn in (resolve_citation, cloud_search_history, cloud_search_transcripts, cloud_get_conversation):
            mcp_app.add_tool(fn)
            registered.append(fn.__name__)

    return registered


def run_mcp_server(inline_endpoints: list[str] | None = None, profile: str | None = None) -> None:
    from mcp.server.fastmcp import FastMCP

    app = FastMCP(MCP_SERVER_NAME, **loopback_http(SHARE_PORT))
    if inline_endpoints:
        eps = {}
        for spec in inline_endpoints:
            if "=" in spec:
                alias, arn = spec.split("=", 1)
                parsed = parse_lambda_arn(arn)
                alias = validate_alias(alias)
            else:
                parsed = parse_lambda_arn(spec)
                alias = default_alias_for(parsed["function_name"])
            eps[alias] = {
                "alias": alias,
                "arn": parsed["arn"],
                "region": parsed["region"],
                "profile": profile,
                "owner": alias,
                "modes": ["ask"],
            }
        register_share_tools(app, endpoints=eps, include_owner_tools=False)
    else:
        register_share_tools(app)
    app.run(transport="streamable-http")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clync-share",
        description="IAM-authenticated MCP relay and CLI for clync-share Lambda endpoints",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conn = sub.add_parser(
        "connect", help="verify IAM access and register a clync-share Lambda ARN, or every share of an account"
    )
    add_connect_args(p_conn)
    p_conn.add_argument("--no-mcp", action="store_true", help="save config only; do not run `claude mcp add`")

    p_avail = sub.add_parser("available", help="list the clync shares an AWS account can see, with their last push time")
    add_available_args(p_avail)

    p_disc = sub.add_parser("disconnect", help="remove a configured clync-share endpoint")
    p_disc.add_argument("alias")

    sub.add_parser("list", help="list configured clync-share endpoints")

    p_ask = sub.add_parser("ask", help="ask a connected clync-share endpoint from the terminal")
    p_ask.add_argument("alias")
    p_ask.add_argument("question")
    p_ask.add_argument("--context", default="", help="optional PR/diff/thread context to evaluate")
    p_ask.add_argument("--context-file", default="", help="optional file whose contents are attached as context")
    p_ask.add_argument("--limit", type=int, default=8)

    p_serve = sub.add_parser("serve", help="run the host-wide streamable-HTTP MCP server relaying configured clync-share endpoints")
    p_serve.add_argument("--endpoint", action="append", default=[],
                         help="inline endpoint (<arn> or <alias>=<arn>); overrides shares.json")
    p_serve.add_argument("--profile", help="AWS profile for inline --endpoint values")

    args = parser.parse_args(argv)

    if args.cmd == "connect":
        print(format_connect_result(*run_connect(args)))
        if not args.no_mcp:
            if _register_claude_mcp():
                print(f"  MCP   : registered `{MCP_SERVER_NAME}` in Claude Code (reload session to use)")
            else:
                print(f"  MCP   : `claude` not on PATH; register the HTTP MCP server {mcp_url(SHARE_PORT)}")
            print(f"  serve : keep one `uvx --from '{PUBLIC_REPO_URL}' clync-share serve` running per host")
        return 0

    if args.cmd == "available":
        print(run_available(args))
        return 0

    if args.cmd == "disconnect":
        if disconnect_endpoint(args.alias):
            print(f"Disconnected {args.alias}")
            return 0
        print(f"No endpoint named {args.alias!r}", file=sys.stderr)
        return 1

    if args.cmd == "list":
        cfg = load_shares()
        eps = cfg.get("endpoints") or {}
        if not eps:
            print(f"No clync-share endpoints configured ({shares_path()}).")
            return 0
        for alias, ep in sorted(eps.items()):
            mark = " [default]" if cfg.get("default_owner") == alias else ""
            prof = f" profile={ep['profile']}" if ep.get("profile") else ""
            print(f"- {alias}{mark}: {ep['arn']} modes={','.join(ep.get('modes', []))}{prof}")
        return 0

    if args.cmd == "ask":
        cfg = load_shares()
        ep = cfg.get("endpoints", {}).get(args.alias)
        if not ep:
            print(f"Unknown endpoint {args.alias!r}; run `clync-share list`.", file=sys.stderr)
            return 1
        ctx = (args.context or "").strip()
        if args.context_file:
            file_ctx = Path(args.context_file).expanduser().read_text(encoding="utf-8").strip()
            ctx = f"{ctx}\n\n{file_ctx}".strip() if ctx else file_ctx
        payload: dict[str, Any] = {"question": args.question, "limit": args.limit}
        if ctx:
            payload["context"] = ctx
        res = invoke_share_lambda(
            ep["arn"],
            "ask",
            payload,
            profile=ep.get("profile"),
            region=ep.get("region"),
        )
        print(_format_ask_response(ep.get("owner", args.alias), res))
        return 0

    if args.cmd == "serve":
        run_mcp_server(args.endpoint or None, profile=args.profile)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

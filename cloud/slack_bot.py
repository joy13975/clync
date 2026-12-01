"""Per-owner Slack bot webhook Lambda (hosted in the owner's AWS account).

Receives Slack Events API webhooks over a Lambda Function URL, verifies the
Slack v0 HMAC-SHA256 signature, ACKs within Slack's 3-second window by invoking
itself asynchronously, and forwards authorized questions (DMs, @mentions in
allow-listed channels, and follow-ups in threads where this bot already replied)
to the owner's `clync-share-<owner>` Lambda (`action="ask"`, `format="slack"`).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

SLACK_API_BASE = "https://slack.com/api"
GITHUB_API_BASE = "https://api.github.com"
SLACK_SIG_MAX_SKEW_SECS = 300
ASK_FORMAT_SLACK = "slack"
ASK_READ_TIMEOUT_SECS = 120
ACK_REACTION = "eyes"
SUPPRESS_REACTION = "+1"
ACTION_SUPPRESS = "suppress"
ASYNC_EVENT_KEY = "_async_slack_event"
SLACK_MAX_MSG_CHARS = 3900
DM_CONTEXT_WINDOW_SECS = 7200
DM_CONTEXT_LIMIT = 12
MAX_LINKED_ITEMS = 3
LINK_MAX_CHARS = 9000
LINK_STATUS_OK = "ok"
LINK_STATUS_INACCESSIBLE = "inaccessible"
LINK_STATUS_ERROR = "error"
SLACK_PERMALINK_RE = re.compile(
    r"https?://[a-z0-9._-]+\.slack\.com/archives/([A-Z0-9]+)/p(\d{16})(?:\?[^\s>|]*)?",
    re.I,
)
GITHUB_LINK_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/(pull|issues|commit|blob)/([^\s>|#?]+)",
    re.I,
)
IGNORED_SUBTYPES = frozenset(
    {
        "bot_message",
        "message_changed",
        "message_deleted",
        "channel_join",
        "channel_leave",
        "channel_topic",
        "channel_purpose",
        "channel_name",
        "channel_archive",
        "channel_unarchive",
        "group_join",
        "group_leave",
    }
)
MENTION_RE = re.compile(r"<@([A-Z0-9]+)(?:\|[^>]+)?>")
SLACK_LINK_RE = re.compile(r"<https?://[^>]+>")
SUPPRESS_SENTINEL_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[/!]no-?bot(?![A-Za-z0-9_-])|\[no-?bot\])",
    re.I,
)
INLINE_TOKEN_RE = re.compile(r"`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|_([^_\n]+)_")
BULLET_LINE_RE = re.compile(r"^\s*(?:•|-|\*)\s+(.*)$")
DEFAULT_LANG = "en"
I18N_MESSAGES: dict[str, dict[str, str]] = {
    "en": {
        "thinking": "_Looking through {owner}'s shared history to answer…_",
        "empty": "Nothing in {owner}'s recorded decisions covers this.",
        "error": "Sorry, I hit an error querying {owner}'s bot. Please try again in a moment.",
        "refuse": "This bot ({owner}) is not enabled in this channel. Ask in an authorized channel or send a DM.",
    },
    "ja": {
        "thinking": "_{owner}の共有履歴を確認して回答を作成しています…_",
        "empty": "{owner}の記録された履歴に該当する判断はありません。",
        "error": "{owner}のボットへの問い合わせ中にエラーが発生しました。少し時間をおいて再度お試しください。",
        "refuse": "このチャンネルでは {owner} のボットは有効になっていません。許可されたチャンネルまたはDMから質問してください。",
    },
    "zh": {
        "thinking": "_正在查阅 {owner} 的共享记录以生成回复…_",
        "empty": "{owner} 的共享记录中没有涉及此问题的相关决定。",
        "error": "查询 {owner} 的机器人时发生错误，请稍后重试。",
        "refuse": "此频道未启用 {owner} 的机器人，请在已授权频道或私信中提问。",
    },
    "ko": {
        "thinking": "_{owner}의 공유 기록을 확인하여 답변을 준비하고 있습니다…_",
        "empty": "{owner}의 공유 기록에 이와 관련된 내용이 없습니다.",
        "error": "{owner} 봇에 질의하는 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
        "refuse": "이 채널에서는 {owner} 봇이 활성화되어 있지 않습니다. 허용된 채널이나 DM으로 질문해 주세요.",
    },
}

_LAMBDA_CLIENT: Any = None
_BOT_IDENTITY: dict[str, str] | None = None
_GH_PEM_CACHE: bytes | None = None
_GH_INSTALL_IDS: dict[str, int | None] = {}
_GH_INSTALL_TOKENS: dict[int, tuple[float, str]] = {}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _allowed_channels() -> set[str]:
    return {c.strip() for c in _env("CLYNC_SLACK_ALLOWED_CHANNELS").split(",") if c.strip()}


def _allow_dm() -> bool:
    return _env("CLYNC_SLACK_ALLOW_DM", "true").lower() == "true"


def build_slack_manifest(
    display_name: str,
    *,
    request_url: str | None = None,
    description: str = "",
) -> dict[str, Any]:
    """Return a Slack App Manifest for one owner's clync-share bot."""
    name = display_name.strip()
    if not name or len(name) > 35:
        raise ValueError(f"Slack app display_name must be 1..35 characters, got {len(name)}")
    event_sub: dict[str, Any] = {
        "bot_events": [
            "app_mention",
            "message.channels",
            "message.groups",
            "message.im",
        ]
    }
    if request_url:
        event_sub["request_url"] = request_url
    return {
        "display_information": {
            "name": name,
            "description": description or f"{name} powered by clync-share",
            "background_color": "#1E293B",
        },
        "features": {
            "app_home": {
                "home_tab_enabled": False,
                "messages_tab_enabled": True,
                "messages_tab_read_only_enabled": False,
            },
            "bot_user": {
                "display_name": name,
                "always_online": True,
            },
        },
        "oauth_config": {
            "scopes": {
                "bot": [
                    "app_mentions:read",
                    "channels:history",
                    "channels:join",
                    "channels:read",
                    "chat:write",
                    "groups:history",
                    "groups:read",
                    "im:history",
                    "im:read",
                    "im:write",
                    "reactions:write",
                    "users:read",
                ]
            }
        },
        "settings": {
            "event_subscriptions": event_sub,
            "interactivity": {"is_enabled": False},
            "org_deploy_enabled": False,
            "socket_mode_enabled": False,
            "token_rotation_enabled": False,
        },
    }


def verify_slack_signature(
    headers: dict[str, str],
    raw_body: str,
    signing_secret: str,
    *,
    now: float | None = None,
) -> bool:
    """Verify Slack's v0 HMAC-SHA256 request signature and timestamp skew."""
    if not signing_secret:
        return False
    lower = {k.lower(): v for k, v in headers.items()}
    ts_str = lower.get("x-slack-request-timestamp", "")
    sig = lower.get("x-slack-signature", "")
    if not ts_str or not sig:
        return False
    try:
        ts = int(ts_str)
    except ValueError:
        return False
    current = time.time() if now is None else now
    if abs(current - ts) > SLACK_SIG_MAX_SKEW_SECS:
        return False
    base = f"v0:{ts_str}:{raw_body}".encode("utf-8")
    digest = hmac.new(signing_secret.encode("utf-8"), base, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"v0={digest}", sig)


def _slack_api(method: str, payload: dict[str, Any], *, token: str | None = None) -> dict[str, Any]:
    tok = token or _env("CLYNC_SLACK_BOT_TOKEN")
    if not tok:
        raise RuntimeError("CLYNC_SLACK_BOT_TOKEN is not set")
    url = f"{SLACK_API_BASE}/{method}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json; charset=utf-8",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    if not out.get("ok"):
        raise RuntimeError(f"Slack API {method} failed: {out.get('error') or out}")
    return out


def _slack_get(method: str, params: dict[str, Any], *, token: str | None = None) -> dict[str, Any]:
    tok = token or _env("CLYNC_SLACK_BOT_TOKEN")
    if not tok:
        raise RuntimeError("CLYNC_SLACK_BOT_TOKEN is not set")
    qs = urllib.parse.urlencode(params)
    url = f"{SLACK_API_BASE}/{method}?{qs}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"}, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    if not out.get("ok"):
        raise RuntimeError(f"Slack API {method} failed: {out.get('error') or out}")
    return out


def _bot_identity() -> dict[str, str]:
    global _BOT_IDENTITY
    if _BOT_IDENTITY is None:
        env_uid = _env("CLYNC_SLACK_BOT_USER_ID")
        env_bid = _env("CLYNC_SLACK_BOT_ID")
        if env_uid:
            _BOT_IDENTITY = {"user_id": env_uid, "bot_id": env_bid}
        else:
            info = _slack_api("auth.test", {})
            _BOT_IDENTITY = {"user_id": info.get("user_id", ""), "bot_id": info.get("bot_id", "")}
    return _BOT_IDENTITY


def _strip_bot_mention(text: str, bot_user_id: str) -> str:
    if bot_user_id:
        text = re.sub(rf"<@{re.escape(bot_user_id)}(?:\|[^>]+)?>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _build_sts_proof(region: str) -> dict[str, Any]:
    session = boto3.Session(region_name=region)
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError("no AWS credentials available for STS proof")
    frozen = creds.get_frozen_credentials()
    host = f"sts.{region}.amazonaws.com"
    url = f"https://{host}/?Action=GetCallerIdentity&Version=2011-06-15"
    req = AWSRequest(method="GET", url=url, headers={"Host": host})
    SigV4Auth(frozen, "sts", region).add_auth(req)
    return {"url": url, "headers": dict(req.headers.items()), "region": region}


def _lambda_client(region: str) -> Any:
    global _LAMBDA_CLIENT
    if _LAMBDA_CLIENT is None:
        _LAMBDA_CLIENT = boto3.client(
            "lambda",
            region_name=region,
            config=Config(read_timeout=ASK_READ_TIMEOUT_SECS, retries={"max_attempts": 1}),
        )
    return _LAMBDA_CLIENT


def _invoke_share(action: str, params: dict[str, Any]) -> dict[str, Any]:
    share_arn = _env("CLYNC_SHARE_LAMBDA_ARN")
    region = _env("AWS_REGION")
    if not share_arn:
        raise RuntimeError("CLYNC_SHARE_LAMBDA_ARN is not set")
    payload = {
        "action": action,
        "params": params,
        "auth": _build_sts_proof(region),
    }
    resp = _lambda_client(region).invoke(
        FunctionName=share_arn,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    raw = resp["Payload"].read().decode("utf-8")
    if resp.get("FunctionError"):
        raise RuntimeError(f"clync-share Lambda error ({resp['FunctionError']}): {raw}")
    data = json.loads(raw)
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"clync-share rejected {action}: {data['error']}")
    return data


def _ask_share(
    question: str,
    thread_context: list[dict[str, str]],
    *,
    asker: dict[str, Any] | None = None,
    linked_context: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "question": question,
        "format": ASK_FORMAT_SLACK,
        "thread_context": thread_context,
    }
    if asker:
        params["asker"] = asker
    if linked_context:
        params["linked_context"] = linked_context
    return _invoke_share("ask", params)


def _link_slack_reply(channel_id: str, reply_ts: str, *, ask_key: str, ask_id: str) -> None:
    try:
        _invoke_share(
            "link_slack_reply",
            {"channel_id": channel_id, "reply_ts": reply_ts, "ask_key": ask_key, "ask_id": ask_id},
        )
    except (BotoCoreError, ClientError, RuntimeError, ValueError) as exc:
        print(f"clync-slack: failed to link fallback reply_ts {reply_ts}: {exc}")


def _channel_allowed(channel: str, allowed_channels: set[str]) -> bool:
    return not allowed_channels or "*" in allowed_channels or channel in allowed_channels


def _is_suppressed(text: str) -> bool:
    return bool(SUPPRESS_SENTINEL_RE.search(SLACK_LINK_RE.sub("", text)))


def _classify_event(
    ev: dict[str, Any],
    *,
    allowed_channels: set[str],
    allow_dm: bool,
    bot_user_id: str,
) -> tuple[str, str] | None:
    """Return `(action, trigger)` or None when the Slack event should be ignored.

    action: `"answer"` | `"suppress"` | `"refuse_channel"`
    trigger: `"dm"` | `"mention"` | `"thread_reply"`
    """
    ev_type = ev.get("type", "")
    if ev_type not in ("app_mention", "message"):
        return None
    if ev.get("bot_id") or ev.get("subtype") in IGNORED_SUBTYPES:
        return None
    user = ev.get("user") or ""
    if not user or (bot_user_id and user == bot_user_id):
        return None
    channel = ev.get("channel") or ""
    if not channel:
        return None
    text = (ev.get("text") or "").strip()
    if not text:
        return None
    suppressed = _is_suppressed(text)

    channel_type = ev.get("channel_type") or ""
    is_dm = channel_type == "im" or channel.startswith("D")

    if ev_type == "app_mention":
        if is_dm:
            return None  # DMs arrive via message.im
        if not _channel_allowed(channel, allowed_channels):
            return None if suppressed else ("refuse_channel", "mention")
        return (ACTION_SUPPRESS if suppressed else "answer", "mention")

    # ev_type == "message"
    if is_dm:
        if not allow_dm:
            return None if suppressed else ("refuse_channel", "dm")
        return (ACTION_SUPPRESS if suppressed else "answer", "dm")
    if not _channel_allowed(channel, allowed_channels):
        return None
    # Mentioned messages in channels are handled by app_mention to prevent duplicate replies.
    if bot_user_id and bot_user_id in MENTION_RE.findall(text):
        return None
    if ev.get("thread_ts"):
        return (ACTION_SUPPRESS if suppressed else "answer", "thread_reply")
    return None


def _extract_turns(
    messages: list[dict[str, Any]],
    current_ts: str,
    *,
    bot_user_id: str,
    bot_id: str,
    owner: str,
) -> tuple[bool, list[dict[str, str]]]:
    bot_participated = False
    turns: list[dict[str, str]] = []
    for msg in messages:
        mts = msg.get("ts", "")
        if mts == current_ts:
            continue
        is_bot = bool((bot_user_id and msg.get("user") == bot_user_id) or (bot_id and msg.get("bot_id") == bot_id))
        if is_bot:
            bot_participated = True
        raw_text = _strip_bot_mention(msg.get("text") or "", bot_user_id)
        if not raw_text:
            continue
        turns.append(
            {
                "speaker": f"{owner} Bot" if is_bot else "teammate",
                "text": raw_text,
            }
        )
    return bot_participated, turns


def _read_thread_context(
    channel: str,
    thread_ts: str,
    current_ts: str,
    *,
    bot_user_id: str,
    bot_id: str,
    owner: str,
) -> tuple[bool, list[dict[str, str]]]:
    """Return `(bot_participated, prior_turns)` from `conversations.replies`."""
    res = _slack_get("conversations.replies", {"channel": channel, "ts": thread_ts, "limit": 30})
    return _extract_turns(
        res.get("messages") or [],
        current_ts,
        bot_user_id=bot_user_id,
        bot_id=bot_id,
        owner=owner,
    )


def _read_dm_context(
    channel: str,
    current_ts: str,
    *,
    bot_user_id: str,
    bot_id: str,
    owner: str,
) -> list[dict[str, str]]:
    """Return recent prior DM turns in chronological order so top-level DM chats retain context."""
    res = _slack_get(
        "conversations.history",
        {"channel": channel, "latest": current_ts, "inclusive": "false", "limit": DM_CONTEXT_LIMIT},
    )
    messages = res.get("messages") or []
    try:
        cur_f = float(current_ts)
    except ValueError:
        cur_f = 0.0
    recent: list[dict[str, Any]] = []
    for msg in messages:
        mts = msg.get("ts", "")
        if mts == current_ts:
            continue
        if cur_f > 0:
            try:
                if cur_f - float(mts) > DM_CONTEXT_WINDOW_SECS:
                    continue
            except ValueError:
                pass
        recent.append(msg)
    recent.reverse()
    _, turns = _extract_turns(
        recent,
        current_ts,
        bot_user_id=bot_user_id,
        bot_id=bot_id,
        owner=owner,
    )
    return turns


def _lookup_user_info(user_id: str) -> dict[str, str]:
    if not user_id:
        return {"name": "", "title": ""}
    try:
        info = _slack_get("users.info", {"user": user_id})
    except (RuntimeError, urllib.error.URLError):
        return {"name": "", "title": ""}
    user = info.get("user") or {}
    profile = user.get("profile") or {}
    name = str(profile.get("display_name") or profile.get("real_name") or user.get("real_name") or user.get("name") or "")
    title = str(profile.get("title") or "").strip()
    return {"name": name, "title": title}


def _lookup_channel_info(channel_id: str, *, is_dm: bool) -> dict[str, str]:
    if not channel_id or is_dm:
        return {}
    try:
        info = _slack_get("conversations.info", {"channel": channel_id})
    except (RuntimeError, urllib.error.URLError):
        return {}
    ch = info.get("channel") or {}
    out: dict[str, str] = {}
    if ch.get("name"):
        out["channel_name"] = str(ch["name"])
    topic = str((ch.get("topic") or {}).get("value") or "").strip()
    if topic:
        out["channel_topic"] = topic[:200]
    purpose = str((ch.get("purpose") or {}).get("value") or "").strip()
    if purpose:
        out["channel_purpose"] = purpose[:200]
    return out


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _load_github_pem() -> bytes | None:
    global _GH_PEM_CACHE
    if _GH_PEM_CACHE is not None:
        return _GH_PEM_CACHE or None
    inline = _env("CLYNC_GITHUB_PRIVATE_KEY_PEM")
    if inline:
        _GH_PEM_CACHE = inline.replace("\\n", "\n").encode("utf-8")
        return _GH_PEM_CACHE
    s3_uri = _env("CLYNC_GITHUB_PRIVATE_KEY_S3_URI")
    if s3_uri.startswith("s3://"):
        bucket, _, key = s3_uri[5:].partition("/")
        if bucket and key:
            s3 = boto3.client("s3", region_name=_env("AWS_REGION") or None)
            _GH_PEM_CACHE = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            return _GH_PEM_CACHE or None
    _GH_PEM_CACHE = b""
    return None


def _build_github_app_jwt(app_id: str, pem_bytes: bytes) -> str:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    now = int(time.time())
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url(
        json.dumps({"iat": now - 60, "exp": now + 540, "iss": app_id}, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    private_key = serialization.load_pem_private_key(pem_bytes, password=None)
    sig = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{payload}.{_b64url(sig)}"


def _github_request(method: str, path: str, *, token: str | None = None) -> Any:
    url = f"{GITHUB_API_BASE}{path}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "clync-share-slack-bot",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = b"{}" if method == "POST" else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _github_allowed_owners() -> set[str]:
    return {o.strip().lower() for o in _env("CLYNC_GITHUB_ALLOWED_OWNERS").split(",") if o.strip()}


def _github_installation_token(owner: str) -> str | None:
    allowed = _github_allowed_owners()
    if allowed and owner.lower() not in allowed:
        return None
    app_id = _env("CLYNC_GITHUB_APP_ID")
    pem = _load_github_pem()
    if not app_id or not pem:
        return None
    owner_key = owner.lower()
    install_id = _GH_INSTALL_IDS.get(owner_key)
    jwt_tok: str | None = None
    if owner_key not in _GH_INSTALL_IDS:
        jwt_tok = _build_github_app_jwt(app_id, pem)
        for path in (f"/orgs/{owner}/installation", f"/users/{owner}/installation"):
            try:
                info = _github_request("GET", path, token=jwt_tok)
                install_id = int(info["id"])
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
        _GH_INSTALL_IDS[owner_key] = install_id
    if not install_id:
        return None
    cached = _GH_INSTALL_TOKENS.get(install_id)
    if cached and cached[0] > time.monotonic() + 120:
        return cached[1]
    jwt_tok = jwt_tok or _build_github_app_jwt(app_id, pem)
    tok_resp = _github_request("POST", f"/app/installations/{install_id}/access_tokens", token=jwt_tok)
    tok = str(tok_resp.get("token") or "")
    if tok:
        # GitHub installation tokens live 60 minutes; refresh after 50 minutes.
        _GH_INSTALL_TOKENS[install_id] = (time.monotonic() + 3000.0, tok)
    return tok or None


def _extract_links(text: str) -> list[dict[str, str]]:
    """Extract up to MAX_LINKED_ITEMS unique Slack or GitHub links from a Slack message."""
    found: list[tuple[int, dict[str, str]]] = []
    seen: set[str] = set()
    for m in SLACK_PERMALINK_RE.finditer(text or ""):
        raw_url = m.group(0)
        ch, digits = m.group(1), m.group(2)
        ts = f"{digits[:10]}.{digits[10:]}"
        q = urllib.parse.parse_qs(urllib.parse.urlparse(raw_url).query)
        thread_ts = (q.get("thread_ts") or [""])[0]
        dedupe = f"slack:{ch}:{thread_ts or ts}"
        if dedupe in seen:
            continue
        seen.add(dedupe)
        found.append((m.start(), {"kind": "slack", "channel": ch, "ts": ts, "thread_ts": thread_ts, "url": raw_url}))
    for m in GITHUB_LINK_RE.finditer(text or ""):
        raw_url = m.group(0).rstrip(".,;)")
        owner, repo, subkind, rest = m.group(1), m.group(2), m.group(3).lower(), m.group(4).rstrip(".,;)")
        dedupe = f"gh:{owner.lower()}/{repo.lower()}/{subkind}/{rest}"
        if dedupe in seen:
            continue
        seen.add(dedupe)
        found.append(
            (m.start(), {"kind": "github", "owner": owner, "repo": repo, "subkind": subkind, "rest": rest, "url": raw_url})
        )
    found.sort(key=lambda item: item[0])
    return [item[1] for item in found[:MAX_LINKED_ITEMS]]


def _user_in_channel(channel: str, user_id: str) -> bool:
    cursor = ""
    for _ in range(5):
        params: dict[str, Any] = {"channel": channel, "limit": 200}
        if cursor:
            params["cursor"] = cursor
        res = _slack_get("conversations.members", params)
        if user_id in (res.get("members") or []):
            return True
        cursor = str((res.get("response_metadata") or {}).get("next_cursor") or "")
        if not cursor:
            return False
    return False


def _fetch_slack_link(
    link: dict[str, str],
    *,
    source_channel: str,
    asker_user_id: str,
    trigger: str,
) -> dict[str, str]:
    ch = link["channel"]
    ts = link["ts"]
    thread_ts = link["thread_ts"]
    url = link["url"]
    try:
        info = _slack_get("conversations.info", {"channel": ch}).get("channel") or {}
    except (RuntimeError, urllib.error.URLError) as exc:
        return {
            "kind": "slack",
            "url": url,
            "title": f"Slack {ch}",
            "status": LINK_STATUS_INACCESSIBLE,
            "content": f"Cannot read linked Slack channel {ch} (bot may not be a member or lacks channel scope: {exc}).",
        }
    ch_name = f"#{info.get('name')}" if info.get("name") else ch
    is_private = bool(info.get("is_private") or info.get("is_im") or info.get("is_mpim"))
    is_member = bool(info.get("is_member"))
    if not is_member and ch != source_channel:
        return {
            "kind": "slack",
            "url": url,
            "title": f"Slack {ch_name}",
            "status": LINK_STATUS_INACCESSIBLE,
            "content": f"Bot is not a member of {ch_name}, so it cannot open this Slack link.",
        }
    if is_private and ch != source_channel:
        if trigger != "dm" or not _user_in_channel(ch, asker_user_id):
            return {
                "kind": "slack",
                "url": url,
                "title": f"Slack {ch_name}",
                "status": LINK_STATUS_INACCESSIBLE,
                "content": f"Linked message is in private channel {ch_name}; cannot cross-post its contents here.",
            }
    try:
        target_ts = thread_ts or ts
        msgs = (_slack_get("conversations.replies", {"channel": ch, "ts": target_ts, "limit": 20}).get("messages") or [])
        if not msgs:
            msgs = (
                _slack_get("conversations.history", {"channel": ch, "latest": ts, "inclusive": "true", "limit": 1}).get(
                    "messages"
                )
                or []
            )
    except (RuntimeError, urllib.error.URLError) as exc:
        return {
            "kind": "slack",
            "url": url,
            "title": f"Slack {ch_name}",
            "status": LINK_STATUS_ERROR,
            "content": f"Failed to read linked Slack thread in {ch_name}: {exc}",
        }
    names: dict[str, str] = {}
    lines: list[str] = []
    for msg in msgs[:20]:
        uid = str(msg.get("user") or "")
        if uid and uid not in names:
            names[uid] = _lookup_user_info(uid)["name"] or uid
        who = names.get(uid) or str(msg.get("username") or "user")
        body = (msg.get("text") or "").strip()[:1000]
        if body:
            mark = " <-- linked" if msg.get("ts") == ts else ""
            lines.append(f"- {who}{mark}: {body}")
    return {
        "kind": "slack",
        "url": url,
        "title": f"Slack {ch_name}",
        "status": LINK_STATUS_OK,
        "content": "\n".join(lines)[:LINK_MAX_CHARS] or "(no readable messages)",
    }


def _fetch_github_link(link: dict[str, str]) -> dict[str, str]:
    owner, repo, subkind, rest, url = link["owner"], link["repo"], link["subkind"], link["rest"], link["url"]
    label = f"{owner}/{repo} {subkind} {rest}"
    try:
        token = _github_installation_token(owner)
    except (BotoCoreError, ClientError, urllib.error.URLError, ValueError) as exc:
        return {
            "kind": "github",
            "url": url,
            "title": label,
            "status": LINK_STATUS_ERROR,
            "content": f"GitHub App authentication failed for {owner}: {exc}",
        }

    try:
        if subkind == "pull":
            num = rest.split("/", 1)[0]
            pr = _github_request("GET", f"/repos/{owner}/{repo}/pulls/{num}", token=token)
            files = _github_request("GET", f"/repos/{owner}/{repo}/pulls/{num}/files?per_page=25", token=token)
            comments = _github_request("GET", f"/repos/{owner}/{repo}/issues/{num}/comments?per_page=15", token=token)
            parts = [
                f"PR #{num}: {pr.get('title', '')}",
                f"State: {pr.get('state', '')} | Author: {(pr.get('user') or {}).get('login', '')} | "
                f"Base: {(pr.get('base') or {}).get('ref', '')} <- {(pr.get('head') or {}).get('ref', '')}",
            ]
            if pr.get("body"):
                parts.append(f"Description:\n{str(pr['body'])[:2500]}")
            file_lines: list[str] = []
            patch_budget = 4500
            for f in files[:25]:
                fname = f.get("filename", "")
                file_lines.append(f"- {fname} ({f.get('status', '')} +{f.get('additions', 0)}/-{f.get('deletions', 0)})")
                patch = str(f.get("patch") or "")
                if patch and patch_budget > 0:
                    excerpt = patch[: min(1200, patch_budget)]
                    file_lines.append(excerpt)
                    patch_budget -= len(excerpt)
            if file_lines:
                parts.append("Changed files & diff excerpts:\n" + "\n".join(file_lines))
            if comments:
                c_lines = [
                    f"- {(c.get('user') or {}).get('login', '')}: {str(c.get('body') or '').strip()[:500]}"
                    for c in comments[-8:]
                ]
                parts.append("Recent comments:\n" + "\n".join(c_lines))
            return {"kind": "github", "url": url, "title": f"{owner}/{repo}#{num}", "status": LINK_STATUS_OK, "content": "\n\n".join(parts)[:LINK_MAX_CHARS]}

        if subkind == "issues":
            num = rest.split("/", 1)[0]
            issue = _github_request("GET", f"/repos/{owner}/{repo}/issues/{num}", token=token)
            comments = _github_request("GET", f"/repos/{owner}/{repo}/issues/{num}/comments?per_page=15", token=token)
            parts = [
                f"Issue #{num}: {issue.get('title', '')}",
                f"State: {issue.get('state', '')} | Author: {(issue.get('user') or {}).get('login', '')}",
            ]
            if issue.get("body"):
                parts.append(f"Body:\n{str(issue['body'])[:3500]}")
            if comments:
                c_lines = [
                    f"- {(c.get('user') or {}).get('login', '')}: {str(c.get('body') or '').strip()[:600]}"
                    for c in comments[-10:]
                ]
                parts.append("Comments:\n" + "\n".join(c_lines))
            return {"kind": "github", "url": url, "title": f"{owner}/{repo}#{num}", "status": LINK_STATUS_OK, "content": "\n\n".join(parts)[:LINK_MAX_CHARS]}

        if subkind == "commit":
            sha = rest.split("/", 1)[0]
            commit = _github_request("GET", f"/repos/{owner}/{repo}/commits/{sha}", token=token)
            msg = ((commit.get("commit") or {}).get("message") or "").strip()
            parts = [f"Commit {sha[:12]}: {msg[:1500]}"]
            patch_budget = 5500
            for f in (commit.get("files") or [])[:20]:
                parts.append(f"- {f.get('filename', '')} (+{f.get('additions', 0)}/-{f.get('deletions', 0)})")
                patch = str(f.get("patch") or "")
                if patch and patch_budget > 0:
                    excerpt = patch[: min(1200, patch_budget)]
                    parts.append(excerpt)
                    patch_budget -= len(excerpt)
            return {"kind": "github", "url": url, "title": f"{owner}/{repo}@{sha[:10]}", "status": LINK_STATUS_OK, "content": "\n\n".join(parts)[:LINK_MAX_CHARS]}

        if subkind == "blob" and "/" in rest:
            ref, fpath = rest.split("/", 1)
            encoded = urllib.parse.quote(fpath, safe="/")
            blob = _github_request("GET", f"/repos/{owner}/{repo}/contents/{encoded}?ref={urllib.parse.quote(ref, safe='')}", token=token)
            if isinstance(blob, dict) and blob.get("encoding") == "base64" and blob.get("content"):
                text = base64.b64decode(blob["content"]).decode("utf-8", "replace")
                return {
                    "kind": "github",
                    "url": url,
                    "title": f"{owner}/{repo}:{fpath}@{ref}",
                    "status": LINK_STATUS_OK,
                    "content": text[:LINK_MAX_CHARS],
                }
        return {"kind": "github", "url": url, "title": label, "status": LINK_STATUS_INACCESSIBLE, "content": f"Unsupported GitHub link format: {url}"}
    except urllib.error.HTTPError as exc:
        reason = "not found or no read access" if exc.code in (401, 403, 404) else f"HTTP {exc.code}"
        return {
            "kind": "github",
            "url": url,
            "title": label,
            "status": LINK_STATUS_INACCESSIBLE if exc.code in (401, 403, 404) else LINK_STATUS_ERROR,
            "content": f"Could not open GitHub link {owner}/{repo} ({reason}).",
        }
    except (urllib.error.URLError, ValueError) as exc:
        return {"kind": "github", "url": url, "title": label, "status": LINK_STATUS_ERROR, "content": f"Failed to fetch GitHub link: {exc}"}


def _collect_linked_context(
    raw_text: str,
    *,
    source_channel: str,
    asker_user_id: str,
    trigger: str,
    thread_context: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    links = _extract_links(raw_text)
    if not links and thread_context:
        # Follow-ups like "try again" or "what about that PR?" inherit links from recent teammate turns.
        recent_teammate = [t["text"] for t in reversed(thread_context) if t.get("speaker") == "teammate"][:2]
        for prev in recent_teammate:
            links = _extract_links(prev)
            if links:
                break
    out: list[dict[str, str]] = []
    for link in links:
        if link["kind"] == "slack":
            out.append(
                _fetch_slack_link(link, source_channel=source_channel, asker_user_id=asker_user_id, trigger=trigger)
            )
        elif link["kind"] == "github":
            out.append(_fetch_github_link(link))
    return out


def _react(method: str, channel: str, ts: str, name: str = ACK_REACTION) -> None:
    try:
        _slack_api(method, {"channel": channel, "timestamp": ts, "name": name})
    except (RuntimeError, urllib.error.URLError):
        # Missing reaction scope or already added/removed must not abort answering.
        return


def _owner_display_name(owner: str) -> str:
    explicit = _env("CLYNC_OWNER_DISPLAY_NAME")
    if explicit:
        return explicit
    return owner.title() if owner.islower() else owner


def detect_lang(text: str) -> str:
    cleaned = SLACK_LINK_RE.sub("", MENTION_RE.sub("", text or ""))
    if re.search(r"[぀-ヿ]", cleaned):
        return "ja"
    if re.search(r"[가-힯ᄀ-ᇿ]", cleaned):
        return "ko"
    if re.search(r"[一-鿿]", cleaned):
        return "zh"
    return DEFAULT_LANG


def _msg(key: str, lang: str, owner: str) -> str:
    table = I18N_MESSAGES.get(lang) or I18N_MESSAGES[DEFAULT_LANG]
    return table[key].format(owner=owner)


def _parse_inline_rich_text(line: str) -> list[dict[str, Any]]:
    """Convert inline *bold* / **bold** / _italic_ / `code` spans into Slack rich_text elements.

    Using native rich_text styles avoids Slack's mrkdwn parser failing on CJK punctuation boundaries.
    """
    elements: list[dict[str, Any]] = []
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(line):
        if m.start() > pos:
            elements.append({"type": "text", "text": line[pos : m.start()]})
        code, bold2, bold1, italic = m.groups()
        if code is not None:
            elements.append({"type": "text", "text": code, "style": {"code": True}})
        elif bold2 is not None:
            elements.append({"type": "text", "text": bold2, "style": {"bold": True}})
        elif bold1 is not None:
            elements.append({"type": "text", "text": bold1, "style": {"bold": True}})
        elif italic is not None:
            elements.append({"type": "text", "text": italic, "style": {"italic": True}})
        pos = m.end()
    if pos < len(line):
        elements.append({"type": "text", "text": line[pos:]})
    return elements or [{"type": "text", "text": line}]


def build_slack_blocks(text: str) -> list[dict[str, Any]]:
    """Build native Slack Block Kit blocks (top context grounding badge + rich_text body/lists)."""
    raw_lines = [ln.rstrip() for ln in text.strip().splitlines()]
    if not raw_lines:
        return []

    blocks: list[dict[str, Any]] = []
    idx = 0
    # If line 1 is an italicized grounding badge (`_..._`), render it first as a subtle context block.
    first = raw_lines[0].strip()
    if len(raw_lines) > 1 and len(first) > 2 and first.startswith("_") and first.endswith("_"):
        badge = first[1:-1].strip()
        if " · " in badge:
            label, rest = badge.split(" · ", 1)
            ctx_text = f"*{label}* · {rest}"
        else:
            ctx_text = badge
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": ctx_text[:2900]}]})
        idx = 1
        while idx < len(raw_lines) and not raw_lines[idx].strip():
            idx += 1

    rt_elements: list[dict[str, Any]] = []
    para_lines: list[str] = []
    bullet_items: list[dict[str, Any]] = []

    def flush_para() -> None:
        if not para_lines:
            return
        elems: list[dict[str, Any]] = []
        for i, ln in enumerate(para_lines):
            if i > 0:
                elems.append({"type": "text", "text": "\n"})
            elems.extend(_parse_inline_rich_text(ln))
        rt_elements.append({"type": "rich_text_section", "elements": elems})
        para_lines.clear()

    def flush_bullets() -> None:
        if not bullet_items:
            return
        rt_elements.append({"type": "rich_text_list", "style": "bullet", "elements": list(bullet_items)})
        bullet_items.clear()

    for ln in raw_lines[idx:]:
        stripped = ln.strip()
        if not stripped:
            flush_para()
            flush_bullets()
            continue
        bm = BULLET_LINE_RE.match(ln)
        if bm:
            flush_para()
            bullet_items.append({"type": "rich_text_section", "elements": _parse_inline_rich_text(bm.group(1).strip())})
        else:
            flush_bullets()
            para_lines.append(stripped)
    flush_para()
    flush_bullets()

    if rt_elements:
        blocks.append({"type": "rich_text", "elements": rt_elements})
    return blocks


def _post_or_update(
    channel: str,
    text: str,
    *,
    reply_thread_ts: str | None,
    placeholder_ts: str | None,
    blocks: list[dict[str, Any]] | None = None,
) -> str:
    if placeholder_ts:
        upd_payload: dict[str, Any] = {"channel": channel, "ts": placeholder_ts, "text": text}
        if blocks is not None:
            upd_payload["blocks"] = blocks
        try:
            _slack_api("chat.update", upd_payload)
            return placeholder_ts
        except (RuntimeError, urllib.error.URLError) as upd_err:
            print(f"clync-slack: chat.update failed, posting new message: {upd_err}")
    payload: dict[str, Any] = {"channel": channel, "text": text}
    if blocks:
        payload["blocks"] = blocks
    if reply_thread_ts:
        payload["thread_ts"] = reply_thread_ts
    res = _slack_api("chat.postMessage", payload)
    return str(res.get("ts") or "")


def _process_async_event(job: dict[str, Any]) -> dict[str, Any]:
    ev = job["event"]
    action = job["action"]
    trigger = job["trigger"]
    channel = ev["channel"]
    ts = ev["ts"]
    thread_ts = ev.get("thread_ts")
    user = ev["user"]
    owner = _env("CLYNC_OWNER") or "owner"
    owner_label = _owner_display_name(owner)
    raw_text = ev.get("text") or ""

    if action == "refuse_channel":
        msg = _msg("refuse", detect_lang(raw_text), owner_label)
        if trigger == "dm":
            _slack_api("chat.postMessage", {"channel": channel, "text": msg})
        else:
            eph: dict[str, Any] = {"channel": channel, "user": user, "text": msg}
            if thread_ts:
                eph["thread_ts"] = thread_ts
            _slack_api("chat.postEphemeral", eph)
        return {"status": "refused_channel", "channel": channel}

    ident = _bot_identity()
    bot_user_id = ident["user_id"]
    bot_id = ident["bot_id"]

    # If BOT_USER_ID was unset during HTTP classification, guard against duplicate mention in message event.
    if ev.get("type") == "message" and trigger == "thread_reply" and bot_user_id:
        if bot_user_id in MENTION_RE.findall(raw_text):
            return {"status": "skipped_duplicate_mention"}

    thread_context: list[dict[str, str]] = []
    if thread_ts:
        bot_participated, thread_context = _read_thread_context(
            channel,
            thread_ts,
            ts,
            bot_user_id=bot_user_id,
            bot_id=bot_id,
            owner=owner_label,
        )
        if trigger == "thread_reply" and not bot_participated:
            return {"status": "ignored_unjoined_thread"}
    elif trigger == "dm" and action != ACTION_SUPPRESS:
        thread_context = _read_dm_context(
            channel,
            ts,
            bot_user_id=bot_user_id,
            bot_id=bot_id,
            owner=owner_label,
        )

    if action == ACTION_SUPPRESS:
        _react("reactions.add", channel, ts, SUPPRESS_REACTION)
        return {"status": "suppressed", "channel": channel}

    question = _strip_bot_mention(raw_text, bot_user_id)
    if not question:
        return {"status": "empty_question"}

    lang = detect_lang(question)
    reply_thread_ts = thread_ts if trigger == "dm" else (thread_ts or ts)
    user_info = _lookup_user_info(user)
    channel_info = _lookup_channel_info(channel, is_dm=(trigger == "dm"))
    asker = {
        "slack_user_id": user,
        "slack_user_name": user_info["name"],
        "slack_user_title": user_info["title"],
        "channel_id": channel,
        "channel_type": ev.get("channel_type") or ("im" if trigger == "dm" else "channel"),
        "trigger": trigger,
        "thread_ts": reply_thread_ts or "",
        "question_ts": ts,
        **channel_info,
    }
    _react("reactions.add", channel, ts)
    placeholder_ts: str | None = None
    try:
        placeholder_payload: dict[str, Any] = {
            "channel": channel,
            "text": _msg("thinking", lang, owner_label),
        }
        if reply_thread_ts:
            placeholder_payload["thread_ts"] = reply_thread_ts
        try:
            placeholder_ts = _slack_api("chat.postMessage", placeholder_payload).get("ts")
        except (RuntimeError, urllib.error.URLError) as ph_err:
            print(f"clync-slack: failed to post placeholder: {ph_err}")
        if placeholder_ts:
            asker["reply_ts"] = placeholder_ts

        linked_context = _collect_linked_context(
            raw_text,
            source_channel=channel,
            asker_user_id=user,
            trigger=trigger,
            thread_context=thread_context,
        )
        result = _ask_share(question, thread_context, asker=asker, linked_context=linked_context)
        answer = (result.get("answer") or "").strip()
        if not answer:
            answer = _msg("empty", lang, owner_label)
        if len(answer) > SLACK_MAX_MSG_CHARS:
            answer = answer[: SLACK_MAX_MSG_CHARS - 3].rstrip() + "..."
        blocks = build_slack_blocks(answer)
        final_ts = _post_or_update(
            channel,
            answer,
            reply_thread_ts=reply_thread_ts,
            placeholder_ts=placeholder_ts,
            blocks=blocks,
        )
        if final_ts and final_ts != placeholder_ts and result.get("ask_key"):
            _link_slack_reply(
                channel,
                final_ts,
                ask_key=str(result["ask_key"]),
                ask_id=str(result.get("ask_id") or ""),
            )
        return {"status": "replied", "channel": channel, "citations": len(result.get("citations") or [])}
    except Exception:
        try:
            _post_or_update(
                channel,
                _msg("error", lang, owner_label),
                reply_thread_ts=reply_thread_ts,
                placeholder_ts=placeholder_ts,
                blocks=[],
            )
        except (RuntimeError, urllib.error.URLError) as notify_err:
            print(f"clync-slack: failed to post error notice: {notify_err}")
        raise
    finally:
        _react("reactions.remove", channel, ts)


def _json_response(status: int, body: Any) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body) if not isinstance(body, str) else body,
    }


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    if isinstance(event, dict) and ASYNC_EVENT_KEY in event:
        return _process_async_event(event[ASYNC_EVENT_KEY])

    headers = (event or {}).get("headers") or {}
    lower = {k.lower(): v for k, v in headers.items()}
    raw_body = (event or {}).get("body") or ""
    if (event or {}).get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")

    signing_secret = _env("CLYNC_SLACK_SIGNING_SECRET")
    if not verify_slack_signature(headers, raw_body, signing_secret):
        return _json_response(401, {"error": "invalid signature"})

    if lower.get("x-slack-retry-num"):
        return _json_response(200, {"ok": True, "ignored": "retry"})

    payload = json.loads(raw_body) if raw_body else {}
    ptype = payload.get("type")
    if ptype == "url_verification":
        return _json_response(200, {"challenge": payload.get("challenge", "")})

    if ptype != "event_callback":
        return _json_response(200, {"ok": True})

    ev = payload.get("event") or {}
    classified = _classify_event(
        ev,
        allowed_channels=_allowed_channels(),
        allow_dm=_allow_dm(),
        bot_user_id=_env("CLYNC_SLACK_BOT_USER_ID"),
    )
    if classified is None:
        return _json_response(200, {"ok": True, "ignored": True})

    action, trigger = classified
    fn_name = getattr(context, "function_name", None) or _env("AWS_LAMBDA_FUNCTION_NAME")
    region = _env("AWS_REGION")
    _lambda_client(region).invoke(
        FunctionName=fn_name,
        InvocationType="Event",
        Payload=json.dumps({ASYNC_EVENT_KEY: {"event": ev, "action": action, "trigger": trigger}}).encode("utf-8"),
    )
    return _json_response(200, {"ok": True, "queued": trigger})

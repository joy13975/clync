---
name: clync-connect
description: "Connect a clync-share Lambda ARN, or every clync share of an AWS account, so this assistant can ask a teammate's shared archive (`ask_<alias>`). Automatically discovers the matching AWS profile for the caller's account (`--caller-account`, default the ARN's account) from `~/.aws/config`, runs the live IAM handshake, and saves `$CLYNC_DATA_HOME/shares.json`. Invoke for `/clync-connect <lambda-arn> [from AWS account <id>]` or `/clync-connect all shares in AWS account <id>`."
allowed-tools: Bash
---

Connect a `clync-share` Lambda ARN passed as the argument (e.g. `arn:aws:lambda:<region>:<account>:function:clync-share-<owner>`), plus the AWS account the user signs in from if given ("from AWS account `<id>`"). When the request is "connect to every clync share in AWS account `<id>`" instead, use the all-shares steps below.

1. Run `clync connect <lambda-arn> --caller-account <id>` directly (omit `--caller-account` when no account was given) — do **not** ask the user for an AWS profile.
   - `clync connect` automatically picks the matching AWS profile from `~/.aws/config` (preferring PowerUser, then Admin, then other roles) for `<id>`, or for the Lambda ARN's account when `--caller-account` is omitted, runs the live IAM handshake, and persists the resolved profile into `$CLYNC_DATA_HOME/shares.json`.
   - If `clync` is not on PATH, run `uv run --project <repo> python <repo>/clync.py connect <lambda-arn> --caller-account <id>` (where `<repo>` is the resolved parent directory of this skill).
   - If `clync` is not installed at all, run `uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" clync-share connect <lambda-arn> --caller-account <id>`.
2. If the handshake fails because the auto-detected AWS SSO session is expired, tell the user the exact profile name and `aws sso login --profile <profile>` command to refresh it, or retry once refreshed.
3. Pass `--profile <p>` only if the user explicitly asked for a specific profile or if `~/.aws/config` has no profile matching the account that was looked up.
4. Report the connected alias, resolved AWS profile, granted modes (`ask` or `ask, owner`), and note:
   - `clync ask <alias> "<question>"` works immediately in the current session.
   - Reload/restart the MCP client to expose the native `ask_<alias>` MCP tool.

To connect every share of an account ("connect to every clync share in AWS account `<id>`"), the account is both where shares are listed and where the caller signs in:

1. Run `clync available --caller-account <id>` to list each share's owner, ARN, and last push time (`never pushed` when its owner has not pushed). Shares this account may not ask show as `REFUSED`; a proxy without the tags that name its share shows as `UNUSABLE`.
2. Run `clync connect --all --caller-account <id>`. It connects every available share with the profile found for `<id>` and names the ones it could not connect. With `clync` absent, use `uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" clync-share available|connect --all --caller-account <id>`.
3. If it reports `no AWS region`, ask the user for the region the shares are in and add `--region <region>`. Expired SSO and a missing profile are handled as in steps 2 and 3 above.
4. Report each connected alias with its last push time, and each share left out with the reason.

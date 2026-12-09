# Connect an Agent to `clync-share`

Agent-executable guide to install or update `clync` on this host and connect a
`clync-share` Lambda ARN (`arn:aws:lambda:<region>:<account>:function:clync-share-<owner>`), or every
`clync` share in an AWS account.

Do **not** ask the user for an AWS profile. Both `clync connect` and `clync-share connect`
auto-select a profile from `~/.aws/config` (preferring PowerUser, then Admin, then other
roles) for one 12-digit AWS account:

- the account named in the request ("... from AWS account `<id>`"), passed as
  `--caller-account <id>`: the account the user signs in from, which is usually **not** the
  account in the ARN, because the share lives in the owner's own account;
- when the request names no account, the account in the Lambda ARN (the owner connecting
  to their own share).

A request reads "connect to `<LAMBDA_ARN>` from AWS account `<id>`". Append
`--caller-account <id>` to every `connect` command below.

A request can also read "connect to every clync share in AWS account `<id>`" (or "which clync shares are
there in AWS account `<id>`"). The account is then both the account to list from and the account to call
from. Follow [Connect to every share of an account](#connect-to-every-share-of-an-account) instead of the
ARN steps.

---

## Step 1 — Detect whether `clync` is already installed

Check if an existing `clync` checkout is linked on this host:

```sh
readlink ~/.local/bin/clync ~/.claude/skills/clync 2>/dev/null || command -v clync || true
```

- **Installed** (a local `clync` repo path was found) → try **Path A** first.
- **Not installed** (no output) → follow **Path B** (lightweight client-only install:
  `boto3` + `mcp` only, zero PyTorch/Postgres/Chrome setup). If the user explicitly asked
  for full local conversation archiving too, see [README.md](../README.md) after connecting.

---

## Path A — `clync` is already installed (update + connect)

Let `<REPO>` be the resolved `clync` repository directory (parent of `clync` or `skill/`).

1. **Check working tree and remote:**
   ```sh
   git -C "<REPO>" status --short
   git -C "<REPO>" remote -v
   ```
   - Ensure `https://github.com/joy13975/clync.git` (or `git@github.com:joy13975/clync.git`) is fetched.
   - If the working tree has uncommitted changes, **do not clobber them** — switch immediately to **Path B** so the share endpoint connects right now, and mention the untouched local changes in your final report.

2. **Pull latest `main` and sync dependencies:**
   ```sh
   git -C "<REPO>" fetch origin main
   git -C "<REPO>" pull --ff-only origin main
   uv sync --quiet --project "<REPO>"
   ```
   - If `pull --ff-only` fails (diverged/rewritten upstream history), **do not force-reset without asking** — switch immediately to **Path B** so the share endpoint connects right now, and mention in your final report that `<REPO>` diverged from `origin/main` and can be realigned later with `git -C "<REPO>" checkout -B main origin/main && uv sync --project "<REPO>"`.

3. **Connect the Lambda ARN** (auto-links `~/.claude/skills/clync-connect` when `~/.claude/skills/clync` points to `<REPO>/skill`):
   ```sh
   uv run --project "<REPO>" python "<REPO>/clync.py" connect "<LAMBDA_ARN>"
   ```

4. **Remove any redundant standalone `clync-share` MCP server** (since updated `clync` MCP now relays `shares.json` directly):
   ```sh
   claude mcp remove --scope user clync-share 2>/dev/null || true
   ```

5. **Verify:**
   ```sh
   uv run --project "<REPO>" python "<REPO>/clync.py" shares
   ```

---

## Path B — Lightweight client-only connect (no `clync` install, or local checkout dirty/diverged)

1. **Ensure `uvx` is installed:**
   ```sh
   command -v uvx || brew install uv
   ```

2. **Install/refresh `clync-share` and connect the Lambda ARN:**
   ```sh
   uvx --refresh --from "git+https://github.com/joy13975/clync#subdirectory=share-client" \
     clync-share connect "<LAMBDA_ARN>"
   ```
   This single command:
   - auto-detects the matching AWS profile from `~/.aws/config` for the caller account (or the ARN's account when none was given);
   - runs a live SigV4 STS IAM handshake against `<LAMBDA_ARN>`;
   - saves `~/.local/share/clync/shares.json` (`0600`);
   - registers the `clync-share` HTTP MCP server URL in Claude Code (`--scope user`). With no `clync` install, start one `clync-share serve` per host yourself (a launchd job or equivalent); `clync mcp-install` does this where `clync` is installed.

3. **If the host uses Codex CLI or OpenCode instead of Claude Code**, register the server URL `http://127.0.0.1:54331/mcp` (`$CLYNC_SHARE_PORT`) as a streamable-HTTP MCP server.

4. **Verify:**
   ```sh
   uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" clync-share list
   ```
   If `claude` is installed, verify the MCP server connects cleanly (`claude mcp list` shows `clync-share` connected).

---

## Connect to every share of an account

Each owner's db-proxy Lambda sits in the database account, named `clync-share-dbproxy-<owner>`, and is tagged
with the owner and the share Lambda's ARN. A reader needs only `lambda:ListFunctions` and `lambda:ListTags` on
Lambda in that account (and the `lambda:InvokeFunction` it already needs to ask a share) to find them. Use the
same install paths as above (Path A with `clync`, Path B with `uvx`); `<CLYNC>` is
`uv run --project "<REPO>" python "<REPO>/clync.py"` for Path A, or
`uvx --refresh --from "git+https://github.com/joy13975/clync#subdirectory=share-client" clync-share` for Path B.

1. **List what exists and how fresh it is** (changes nothing):
   ```sh
   <CLYNC> available --caller-account <id>
   ```
   One line per share: owner, share ARN, time of the last successful push (`never pushed` when its owner has not
   pushed yet). A share this account may not ask is listed as `REFUSED`; a proxy lacking the tags that name its
   share is listed as `UNUSABLE` (its administrator must run `deploy-data` again). The region is the profile's
   configured one; pass `--region <region>` when the profile has none.
2. **Connect to every share that lists as available**, or to one of them:
   ```sh
   <CLYNC> connect --all --caller-account <id>      # every available share, one alias per owner
   <CLYNC> connect "<LAMBDA_ARN>" --caller-account <id>   # just one
   ```
   `--all` handshakes with each share through the caller account's profile and saves each in `shares.json` with
   that profile. Shares it could not connect (refused, unusable) are named under `Not connected:`; it fails when
   the account holds no share at all. `--all` takes no `--as` or `--default`.
3. **Verify** as in the steps above (`clync shares` or `clync-share list`).

Report each connected alias with its last push time, and each share left out with the reason.

---

## Handling AWS authentication errors

- **Expired AWS SSO session:** the error names the auto-detected profile (e.g. `using auto-detected AWS profile '<profile>'`). Have the user refresh SSO (`aws sso login --profile <profile>`) and re-run the `connect` command.
- **No matching profile in `~/.aws/config`:** tell the user which 12-digit AWS account ID was looked up (the `--caller-account` value, else the one in `<LAMBDA_ARN>`) and ask which AWS profile to pass with `--profile <name>`.
- **`no AWS region`** from `available` or `connect --all`: the profile has no region configured; ask which region the shares are in and pass `--region <region>`.

---

## What to report when done

State:
1. Connected alias, resolved AWS profile, granted modes (`ask` or `ask, owner`), and whether Path A (full `clync` updated) or Path B (standalone `clync-share` fallback, plus why Path A was skipped if applicable) ran.
2. Immediate CLI usage works now without restarting:
   - Path A: `clync ask <alias> "<question>"`
   - Path B: `uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" clync-share ask <alias> "<question>"`
3. Restart / open a new assistant session to expose the native `ask_<alias>` MCP tool.

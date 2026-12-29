# clync

**Your AI conversations, remembered across tools.**

Search conversations and coding sessions live or from a local archive. Recover a decision,
find the session behind a fix, or revisit your reasoning with supporting transcripts.

[Sources](#sources) · [Live session search](#live-session-search) · [Quick start](#quick-start) · [Connect](#connect-an-assistant) · [Usage](#usage) · [Dream](#dream)

## Sources

| Imported from | What is included |
| --- | --- |
| **claude.ai** | Conversations and project documents |
| **ChatGPT** | Conversations, including project threads |
| **Claude Code** | Local interactive CLI sessions |
| **Codex CLI** | Local interactive terminal sessions |
| **Pi** | Local primary-session tree history, including forks and pre-compaction messages |
| **OpenCode v2** | Local root sessions, including archives and forks (when configured) |
| **Artiport** | Static artifact text, canonical links, revisions, and copy provenance (when configured) |

> [!NOTE]
> **Grok Build history is not imported, but is live-searchable below.** Codex Desktop, headless runs, and
> separate subagent transcripts are also excluded. Connecting an MCP client
> does not add its history to clync.

An imported coding session stays searchable after its harness expires, compresses or deletes
the transcript. A chat deleted on claude.ai or ChatGPT is removed at the next sync.

## Live session search

Find current **Claude Code, Codex (CLI/Desktop), OpenCode v2, Pi, and Grok Build** sessions
without a sync, Postgres, embeddings, a content index, or a background watcher.
The live CLI needs Python 3.11+; file-backed search also needs `rg` on PATH:

```sh
python3 clync.py sessions search "authentcation cookie" --repo my-project
python3 clync.py sessions search "scheduler" --source claude_code,codex_cli --json
python3 clync.py sessions read '<reference>' --around '<anchor>'
```

Queries are lexical keywords, not semantic questions. A session matches on any of the words:
its best passage is ranked by the words found there, rare ones counting most, and each hit
names the words it matched. Words are case-insensitive; ASCII words of length five or more
tolerate one insertion, deletion, substitution, or adjacent transposition. Identifier
separators/camel case and full-width ASCII are folded; Japanese keywords and JSON-escaped
text are supported.

For Claude Code, Codex and Pi, the fast default verifies candidate records with literal query
anchors and independently matches session titles. When a word is found nowhere, it broadens to
that word's fuzzy candidates. **It does not enumerate every fuzzy-only match of a word that
anchored hits already contain.** Use `--exhaustive` for that. OpenCode and Grok verify all potentially matching
passages, including fuzzy-only matches. `--exact` disables typo tolerance for every source.
Matching coverage is reported separately from source availability. Reads are bounded and
content-hashed; search again after a stale-anchor error.

Default content is primary-session conversation text, including structured answers
to questions. Claude Code SDK runs are excluded; Codex interface origin does not
exclude Desktop sessions. `--include-subagents` includes child transcripts;
`--include-tools` also searches reasoning and tool records with their own attribution.
Use `--sender user` for the user's own words, `--repo` for a directory component or
native project root name, and `--since` for file-modification/native session-update time.

`CLYNC_CC_ROOT`, `CLYNC_CODEX_ROOT`, and `CLYNC_GROK_ROOT` override native roots
(Grok's root contains `sessions/`). OpenCode uses the executable configuration described
below and requires the local service and `lsof`. Search verifies that the service PID
holds the configured native SQLite database open, then filters raw message/part candidates
in a read-only snapshot before decoding them. It creates no content index or transcript copy.
Configured executable wrappers must forward both `api get` and `debug paths db` commands.
The supported release/schema contract is pinned in [`live_opencode.py`](live_opencode.py).
An unsupported release/schema, remote service, or unverifiable database reports unavailable;
there is no full-history API fallback. Hit reads still use OpenCode's projected API.
Concurrent database commits are reported as partial coverage with snapshot results.
Missing sources, changing files, and pending JSONL tails are explicit coverage states;
the CLI exits **2** for partial/unavailable coverage while still returning verified hits.

MCP exposes the same engine as **`search_sessions`** and **`read_session`**. Server
startup and live requests do not initialize the archive or warm a model. Archived
tools initialize the store on first use. Restart the shared server after updating.
Pi reads native JSONL directly using candidate-first `rg` scans, without invoking a Pi CLI.
The default root follows `PI_CODING_AGENT_DIR` (normally `~/.pi/agent`);
`CLYNC_PI_ROOT` overrides its sessions directory. Both grouped and flat session roots work.
Live reads follow tree edges, not append-order siblings, and report ambiguous branches.
Codex rollouts that Codex has compressed (`.jsonl.zst`) are searchable in the archive only.
Pi user-role messages are labelled `pi_user`: human authorship is not encoded in the
source, so `--sender user` excludes them. Omit that filter to search them.

`clync sync-pi` ingests primary Pi sessions and indexes them; `--no-index` skips
embedding and `--full` reparses all sessions. Regular sync also includes Pi.
Archive history retains entry/ancestor labels and excludes tool-output bodies and
delegated children. Unchanged files are skipped. Duplicate session IDs or incomplete
files fail explicitly instead of being silently indexed as complete.

## Quick start

> [!WARNING]
> Archive indexing and semantic relevance search use local embeddings and can consume substantial
> CPU/GPU resources. There is no full embedding opt-out: `sync --no-index` skips
> indexing for that run only; scheduled sync still indexes.

Requires **macOS**, Chrome signed into both web accounts, `uv`, Python 3.11–3.14,
Homebrew, and Claude Code. From the cloned repository:

```sh
brew install postgresql@17 pgvector

# Chrome profile display names; both can use the same profile.
export CLYNC_CLAUDE_PROFILE="Your Claude profile"
export CLYNC_CHATGPT_PROFILE="Your ChatGPT profile"

uv run python clync.py setup
uv run python clync.py sync
uv run python clync.py doctor
```

Setup prepares the database, registers Claude Code tools and skills, and schedules
daily sync. The separate `sync` command imports and indexes your history.

<details>
<summary>Paths and authentication</summary>

- Full sync requires `~/.claude/projects` and `~/.codex`; override with
  `CLYNC_CC_ROOT` and `CLYNC_CODEX_ROOT`.
- PostgreSQL defaults to `/opt/homebrew/opt/postgresql@17/bin`. Use
  `CLYNC_PG_BIN` for another installation with pgvector `>= 0.8.0` for PostgreSQL 17
  (`0.8.4+` recommended for VACUUM HNSW fixes; earlier `0.8.x` runs with a warning).
- Cookie access uses the macOS login keychain. Refresh expired web logins
  in the selected Chrome profile.

</details>

## Connect an assistant

One server per host serves every harness. `clync setup` (or `clync mcp-install` alone)
starts it under launchd (`io.clync.mcp`, restarted if it dies) and registers its URL,
`http://127.0.0.1:$CLYNC_MCP_PORT/mcp` (default port 54330), with each of Claude Code,
Codex, OpenCode and Pi that is installed; `clync-share` is served the same way on
`$CLYNC_SHARE_PORT` (default 54331) and registered with Claude Code. Open a new session
in each harness afterwards. If the server is down, every tool call fails with a
connection error until launchd restarts it; `clync doctor` shows the state.

The server listens on loopback only and refuses any request whose `Host` or `Origin`
is not a loopback name, so a web page cannot reach it through DNS rebinding. Any local
process of the same machine can still call it and read your history, exactly as it
could read the session files themselves.

OpenCode discovers compatible skills separately from MCP servers. Loading the Clync
skill does not connect its tools, and importing OpenCode history below does not
register an MCP client. `/mcps` manages configured connections; default Code Mode
exposes connected tools through catalog discovery. Configuration reloads automatically.

**Grok Build:** [Claude compatibility](https://docs.x.ai/build/features/mcp-servers#compatibility),
enabled by default, discovers the registration in `~/.claude.json`.
Any other MCP client that speaks streamable HTTP can use the same URL.
`doctor` checks Claude Code by default; `--mcp-client codex` checks Codex registration,
while the OpenCode check queries the current location's live connection state. Both also
check that the service listens.

Ask “Why did I choose Postgres?” or “Find the session where we fixed ChatGPT sync.”

Use `search_sessions` / `read_session` for live coding-session finding.
`search_history` returns archived transcript matches, `search_insights` the distilled
positions, and `get_conversation` an archived transcript.

## Usage

Run from the repository directory:

```sh
# Search original conversations.
uv run python clync.py search "authentication" --repo my-project

# Read an archived hit without fetching the whole conversation.
uv run python clync.py read '<unit-id>' --from-idx 10 --to-idx 20 --sender user

# Recall insights and supporting conversations.
uv run python clync.py dream recall "local model requirements" --evidence

# Check scheduled sync or browse commands.
uv run python clync.py status
uv run python clync.py --help
```

Use `sync-app`, `sync-chatgpt`, `sync-cc`, `sync-codex`, or `sync-opencode` for one source.
Each command has `--help`.

### OpenCode

`clync sync-opencode` reads the local OpenCode v2 service through the installed
`opencode` CLI, then indexes the imported transcripts. It uses OpenCode's existing
authentication and service discovery; no cookies or API token are needed.

To include it in ordinary and daily sync, save
`{"command":"/absolute/path/to/opencode"}` in `$CLYNC_DATA_HOME/opencode.json`
(default `~/.local/share/clync/opencode.json`). Use `command -v opencode` to find
the executable. `CLYNC_OPENCODE_CONFIG` selects another configuration file.
A configured source that becomes unavailable fails loudly without preventing
the other sources from syncing. The standalone command can also resolve
`opencode` from PATH when no configuration exists.

Only root sessions are imported; archived sessions and forks remain included.
Child/subagent transcripts are never exported. Synthetic/system messages,
subagent invocations, and **all tool-result bodies are excluded from storage**,
including raw metadata. User text, assistant prose/reasoning, compact tool intent,
and structured user answers to questions are retained. Root sessions started
headlessly are included: OpenCode does not expose a standard interactive-origin
field. Binary attachments are not imported.

Search with `--source opencode`; supported facets are `repo`, `session`, `model`,
and `sender`. Session IDs in clync are prefixed with `opencode:`. In-flight exports
are marked dirty and retried on the next sync. `--full` re-exports every root;
`--no-index` skips indexing for that run. Imported conversations are eligible for
Dream processing like the other transcript sources.

For Artiport, save `{"url":"https://YOUR-ARTIPORT","token":"READ_ONLY_TOKEN"}` in
`$CLYNC_DATA_HOME/artiport.json` (default `~/.local/share/clync/artiport.json`), with
file permissions `600`. `CLYNC_ARTIPORT_CONFIG` can select another configuration
file. One Artiport server is configured at a time; switching its instance removes
records imported from the previous instance after verifying the new inventory.
Run `clync sync-artiport` once; the configured server also joins the daily
sync. Indexing does not renew artifact retention. Archived artifacts remain
searchable; payload deletion removes their imported text and embeddings, even
with `--no-index`. Search with `--source artiport` or the normal all-source tools.
Artifact text is excluded from Dream distillation so expiration cannot leave a
permanent distilled copy.
After updating clync, restart the shared server on the new source with
`launchctl kickstart -k gui/$(id -u)/io.clync.mcp` (`io.clync.share` for `clync-share`);
the CLI loads it immediately.

## Dream

Dream distills history into cited insights, distinguishing your positions from
assistant suggestions and recording revisions. Backfill existing history with:

```sh
uv run python clync.py dream backfill --max-calls 30
uv run python clync.py dream status
```

Backfills are resumable. Scheduled Dream runs process new activity after an
initial watermark-only run. Dream sends transcript content through Claude Code;
usage and billing depend on its authentication. The isolated worker uses the
Claude user settings' `env` and `apiKeyHelper`, including a configured provider.
It excludes other settings and retains inherited credentials when no user
settings file exists.

Use `--no-dream` with `install` or `setup` to disable scheduled Dream inference
while keeping history sync and indexing. Explicit `dream run` and `dream backfill`
commands remain available.

`install` and `setup` also register a separate Postgres LaunchAgent. It starts
the database at login and restarts it after an exit, independently of the daily
sync. Run `clync install` once to add supervision to an existing installation;
pass the same profiles, schedule, and Dream preference as before. `doctor`
reports missing database supervision. `uninstall` removes both launchd jobs
and stops the database while retaining its data.

## Cloud `clync-share` (opt-in serverless AWS)

`clync-share` deploys an encrypted per-owner Postgres schema, an arm64 ECR Container Lambda in
the owner's own AWS account, and a small db-proxy Lambda beside the database (direct `lambda:InvokeFunction` with per-call SigV4 STS verification — no ALB/API Gateway)
exposing two optional interfaces: owner-only full recall (`search_history`, `resolve_citation`)
and read-only, live-redacted teammate Q&A (`ask_<owner>`) with opaque citation handles
(`clync-<owner>-<rand>`). See [ADR 0006](docs/adr/0006-serverless-clync-share.md) and the
agent-executable [connect guide](docs/connect.md). To share your own store, an agent follows the
[share guide](docs/share.md): you confirm a scope (which origins, directories and projects may leave the
machine) before anything is pushed, and can change it later. Once shared, the daily sync keeps the share current (`daily-push-on` / `daily-push-off`).

**One-sentence agent onboarding (works whether `clync` is installed or not):**

> Read `https://raw.githubusercontent.com/joy13975/clync/main/docs/connect.md` and install/update clync on this host, then connect to `arn:aws:lambda:<region>:<account>:function:clync-share-<owner>` from AWS account `<id>`

**Connect from an existing `clync` install (auto-detects the matching AWS profile from `~/.aws/config`; `--caller-account` names the account you sign in from, which is not the ARN's account unless you are the owner):**

```sh
clync connect arn:aws:lambda:<region>:<account>:function:clync-share-<owner> --caller-account <id>
clync available --caller-account <id>        # every share the account can see, with its last push time
clync connect --all --caller-account <id>    # connect to every one of them
clync shares
clync ask <owner> "What did we decide about HNSW parameters?"
clync resolve-citation clync-<owner>-<id>   # owner only
```

Or invoke `/clync-connect <lambda-arn>` in Claude Code (`clync setup` installs the `clync-connect` skill alongside `clync` and `clync-ops`).

**Connect without installing `clync` (teammates, zero PyTorch/Postgres):**

```sh
uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" \
  clync-share connect arn:aws:lambda:<region>:<account>:function:clync-share-<owner> --caller-account <id>
```

## Data and resources

History and the index live under `~/.local/share/clync` by default
(`CLYNC_DATA_HOME` overrides it). Embeddings run locally. Retrieved content
is shared with the assistant that queries it.

`uv run python clync.py unsetup` removes the scheduler and Claude Code integration,
stops the database and the shared MCP servers, unregisters them from every harness,
and retains its data. After an update that changes the database's launch settings,
`clync setup` restarts it with the new ones.

<details>
<summary>Staying out of the way</summary>

`CLYNC_RESOURCE_FRACTION` controls embedding thread counts relative to logical
CPUs; explicit thread-pool variables take precedence.
`CLYNC_EMBED_DEVICE=cpu` keeps embedding off the GPU.

</details>

---

[Search guide](skill/SKILL.md) · [Architecture](docs/adr/) · [Dream design](docs/adr/0004-dream-layer.md)

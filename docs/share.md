# Share a `clync` Store as `clync-share`

Agent-executable guide to publish the owner's local `clync` history as a `clync-share` Lambda in
the owner's own AWS account. A request reads "read this guide and share my clync db to AWS account
`<hosting-account-id>`". `<REPO>` is the `clync` checkout on this host and `<owner>` is the owner's
short slug (for example `alice`). Run every command from `<REPO>`.

The owner's store mixes work and private history, so **nothing leaves the machine until the owner
has confirmed a share scope** (Steps 3 to 3d). Do not skip, shorten, or pre-answer those steps.

A scope is four allow-lists, a deny-list and a content check. The allow-lists decide per conversation; the
content rules (keywords, meanings, topics, leftovers) decide per **segment** (defined below):

- **origins**: where a conversation came from (`claude_code`, `codex_cli`, `opencode`, `pi`,
  `claude_ai`, `chatgpt`, `artiport`);
- **path prefixes**: directories. A conversation with a working directory is shared only if its origin
  is allowed **and** its directory is under a prefix (`/work/ao` admits `/work/ao/x`, not `/work/aox`).
  A conversation with no working directory (a web chat) follows its origin, and then that origin's
  project list;
- **accounts**, optional and per origin: for a web-chat origin that records which account a chat came
  from, only chats from a listed account are shared. What each origin records:
  - `claude_ai` records the **organisation id** (a UUID, not an email or a name) of every chat. If the
    owner's login spans several organisations, they show up as separate accounts. `clync whoami
    --claude-profile <profile>` prints each organisation's name next to its id, so you can tell the owner
    which is which.
  - `chatgpt` records **no account** (no email, workspace or organisation is stored). The survey says
    `"accounts": "not recorded"`; tell the owner that ChatGPT chats cannot be limited by account, and
    that the origin can only be shared whole, by project, or left out. `scope-set` refuses `--account`
    for it.
  - Any other origin without working directories is the same as `chatgpt` unless its survey entry lists
    accounts.
- **projects**, optional and per origin: for a web-chat origin (`chatgpt`, `claude_ai`) with a project
  list, only chats in a listed project are shared, matched on the project's name; a chat in no project is
  left out. An origin with no project list shares all its chats. Project lists do not affect conversations
  that have a working directory.

A web chat is shared only if its origin is allowed, **and** its account is in that origin's account list
(when it has one), **and** its project is in that origin's project list (when it has one). No list means no
restriction on that axis. Account and project lists do not affect conversations that have a working
directory.

A **segment** is a run of consecutive messages inside one conversation, short enough to be about one thing:
messages are added to a segment, in order, until the next one would take its chunk text past about 30,000
characters (`SEGMENT_CHARS` in `cloud/scope_topics.py`), and that message starts the next segment. A short conversation is one
segment. A long coding session is many, each with its own subject. Segments are cut from the
stored chunks only, the same way every time, and a segment is named by its conversation id and its first
message index (`<unit_id>@<first message>`). Appending messages to a conversation never changes an earlier
segment: only the last one can grow. A conversation that is not indexed yet is one segment with no vector.

The **deny-list** is separate. A keyword in a conversation's title or summary leaves the whole conversation out.
A keyword in a message leaves out **only the segment holding that message**, so one stray word does not remove
a long session. Matching is case-insensitive, on literal text, not on whole words and not as a pattern, so
`rela` also matches `relationship`.

A deny rule can also be a **meaning**: a short description such as "dating and personal relationships".
Every segment has a meaning vector (the average of its chunks' stored vectors), and a segment whose similarity
to the description is at or above a cut-off the owner agreed is left out. Unlike a keyword it catches text
that never uses the word.

The **content check** sorts what is left by what it is about, per topic and not per segment. The segments are
grouped into topics by meaning, and **topics are sized by text** (characters, with an approximate token count
and the topic's share of all in-scope text), not by how many conversations they hold. Near-identical segments
(thousands of automated sessions with one title and one prompt) are collapsed into one weighted item before
grouping, so they cannot take several topics. The owner drops whole topics. Dropping a topic removes the
segments in it from their conversations and keeps the rest: a long session about two subjects is pushed
without the dropped subject's segments, and a conversation whose every segment is dropped is not pushed at all.
A segment that lies far from the bulk of its nearest topic, judged against that topic's own spread of
similarities (more than `MODIFIED_Z` robust deviations below its median, the usual outlier cut-off), or that has no vectors
yet, is a **leftover**: it is held back, not pushed, until the owner decides it. `push` refuses to run until a
topic decision is saved.

Derived insights (`dream`) are shared only when every message they cite is in a segment that is pushed (the
conversation passes the allow-lists and no rule above removes the segment holding the cited message), and only
if the insight's own text holds no deny keyword. An insight with no recorded sources, or citing a message that
no longer exists, is left out.

The scope, the saved topic decision (with each topic's centre and the threshold for fitting it, so later
segments can be sorted without grouping again) and the owner's per-conversation and per-segment decisions
live in `$CLYNC_DATA_HOME/share_scope_<owner>.json`, enforced on the owner's machine before encryption. A topic
proposal, which changes nothing, lives in `$CLYNC_DATA_HOME/share_topic_proposal_<owner>.json`.

---

## Step 1: Survey the local store

```sh
uv run python cloud/deploy.py scope-survey
```

It prints JSON with counts, directory paths, project names and account ids only (never titles or content):

- `origins`: units per origin, and how many of them carry a working directory;
- `insights`: derived insights, which follow their sources and are not an origin;
- `web_chats`: for each origin without working directories, `units`, `by_project` (units per project name)
  and `no_project` (units in none), then `accounts`: either `"not recorded"` or, per account id, the same
  three numbers (so projects appear under each account); units with no account id, if any, are under
  `no_account`;
- `directories`: units per directory one level below the home directory (or `/` for paths outside it),
  split by origin.

Look deeper under one directory, one level at a time:

```sh
uv run python cloud/deploy.py scope-survey --under "<DIRECTORY>"
```

## Step 2: Recommend a scope and ask the owner

Judge from the counts and paths which directories are work and which are private. The tool does not
classify; you do. Then tell the owner, in plain words:

1. The origins you recommend, and why (for example: only the origins the owner actually syncs for work).
2. The path prefixes you recommend, each with its unit count as evidence.
3. What will be **left out**: every other origin and directory, with counts, and the insights that
   depend on them.
4. That an origin carrying working directories needs at least one prefix, and that `/` means every
   directory.
5. For each web-chat origin listed under `web_chats`:
   - if `accounts` lists ids, show the per-account counts (with `clync whoami` names for `claude_ai`) and
     recommend one of: every account; named accounts only. State what is left out, with counts;
   - if `accounts` is `"not recorded"`, tell the owner the account is not recorded for that origin and
     cannot be filtered;
   - show the per-project counts and recommend one of: leave the origin out; share named projects only
     (name them with their counts); or share the whole origin. State what is left out: for named
     projects, every other project and the `no_project` chats, with counts.

Ask "Any adds or removals?" and **wait**. Do not run Step 3 until the owner has confirmed or changed the
list in their own words.

## Step 3: Set the scope

```sh
uv run python cloud/deploy.py scope-set --owner <owner> \
  --origin <origin> [--origin <origin> ...] \
  --path-prefix <directory> [--path-prefix <directory> ...] \
  [--project <origin> "<project name>" ...] \
  [--account <origin> "<account id>" ...] \
  [--deny "<keyword>" ...] \
  [--deny-meaning "<description>" <cut-off> ...]
```

`--project` and `--account` take the origin and the name or id as two arguments and are repeatable; quote a
name that contains spaces, for example `--project chatgpt "Work"`. `--deny` takes one keyword, may repeat,
and keeps spaces and non-ASCII letters (`--deny "Résumé"`); add it only for a keyword Step 3b tested and the owner
confirmed. `--deny-meaning` takes a description and a cut-off between 0 and 1 and may repeat; add it only
for a pair Step 3b tested and the owner confirmed. It loads the local embedding model once per description
and saves the description's vector, so `push` never loads the model. `~` is expanded. The command replaces
the allow-lists and deny rules whole but keeps the saved topic decision and the per-conversation decisions
(Steps 3c and 3d), and refuses an unknown origin, an
origin that carries directories but has no prefix, a `--project` or `--account` for an origin that is not in
`--origin`, a project name or account id the store does not have for that origin (the error lists the ones
it has), an `--account` for an origin that records no account, and a blank `--deny`. Show the result back
to the owner:

```sh
uv run python cloud/deploy.py scope-show --owner <owner>
```

## Step 3b: Test the deny keywords and meanings

Step 3 has saved the agreed origins, directories, accounts and projects, with no `--deny`. Ask the owner for words that mark private
matter, for example a hobby or a person's name. **An untested deny keyword must not be set**: a word that
is private in one conversation is often ordinary work in another (`relationship` appears in work about
customers).

For **each** word, run the dry run:

```sh
uv run python cloud/deploy.py scope-test-deny --owner <owner> --keyword "<word>" [--keyword "<word>" ...] [--sample 10]
```

It measures against the saved scope's allow-lists and ignores any deny-list already saved in it. It changes nothing, and it
**prints conversation text**: titles and a short window around the first match, from the owner's own store,
for you to read. Do not paste that text anywhere other than your answer to the owner. For each keyword it
reports:

- `segments_removed` and `text_removed` (characters, approximate tokens and the share of all in-scope text):
  what the word takes out. A word in one message removes that segment only; `conversations_removed_whole`
  counts the conversations it empties entirely (a hit in the title or summary, or in every segment);
- `excluded`: how many in-scope conversations and insights lose anything, split `by_origin`,
  `by_directory` (top-level directories) and `by_project` (web chats);
- `sample`: up to `--sample` hits spread across the matches, one per conversation and title, each with title,
  origin, directory or project, date, where in the conversation it sits and the matching text window.
  `matched_directly` is how many conversations hold the word themselves; the rest of `excluded` are insights
  that cite a removed message.

Read the sample and tell the owner, for each word, how many conversations it would drop and whether any
of them look like work. When work is caught, propose a narrower phrase or dropping the word, and test
again. Set the deny-list only after the owner has confirmed the tested result: run the Step 3 command
again with the same flags plus `--deny "<keyword>"` for each confirmed word (it replaces the allow-lists
and deny rules whole), then `scope-show`.

**A meaning rule is tested the same way.** Ask the owner for subjects to keep out, describe each in a
short phrase, and run:

```sh
uv run python cloud/deploy.py scope-test-deny --owner <owner> --meaning "<description>" [--meaning "<description>" ...] [--sample 10]
```

It embeds each description once with the local embedder, ranks the in-scope segments by similarity,
and changes nothing. Per description it prints `levels`: for each of eight similarity levels (steps of 0.05
down from the top match), `at_or_above`, the segments and conversations a cut-off at that level would drop and
their `text` (characters, approximate tokens, share of all in-scope text), and `sample`, segments closest to
that level from distinct conversations (title, origin, directory or project, where the segment sits, a short
`excerpt` of its text, similarity). `without_vectors` counts segments with no vectors yet, which cannot be
ranked. Read the samples from
the top level down and find the level where the conversations stop being about the subject. Tell the owner
that level and what a cut-off there would drop. A cut-off too low drops work; too high leaves private
matter. When the owner confirms, run the Step 3 command again with the earlier flags plus
`--deny-meaning "<description>" <cut-off>`, then `scope-show`, which lists each rule by its text and
cut-off.

## Step 3c: Group the rest into topics

Keywords and meanings catch what the owner can name. Topics catch the rest, and the owner reviews them per
topic, so the work depends on the number of topics, not conversations or segments.

```sh
uv run python cloud/deploy.py scope-topics --owner <owner> --topics <N> [--sample 8]
```

It groups the segments that pass the allow-lists, the keyword list and the meaning rules into `N` topics, using
only the stored vectors (no model, deterministic: the same store and `N` give the same topics). Topics are
printed largest text first. Each has `segments`, `conversations`, `text` (characters, `approx_tokens` and
`share` of all in-scope text), `by_origin_text_share`, `leftover_at_grouping`, and `sample`: segments from the
topic's centre to its edge, from distinct conversations with distinct titles, each with origin, directory or
project, where in the conversation the segment sits, a short `excerpt` of its text, its similarity to the
centre and `fits_topic`. The top level reports `collapsed_segments` (segments merged into a near-identical
one before grouping), `leftover_at_grouping` (segments already far from their topic's bulk, which are held
back at push like any leftover; see Step 3d) and `without_vectors` (not indexed yet, held as leftovers). The
result is only a **proposal**: nothing shared changes, and running it again replaces the proposal but not a
saved decision. The output **prints conversation titles and text excerpts**: do not paste them anywhere other
than your answer to the owner.

Choose `N`: start in the tens (20 to 40 for several thousand conversations). Read the samples. When one
topic's excerpts visibly mix unrelated subjects, run it again with a larger `N`; when several topics are the
same subject, with a smaller one. A segment that mixes subjects lands in the topic it is nearest to, so for
sensitive subjects also set a keyword or meaning rule.

Then tell the owner in plain words what each topic is about (from its excerpts, in your own words), how large it
is by text share, which topics you recommend dropping and why, and what dropping them removes (text share, and
that a conversation keeps its other segments). **Wait** for the owner's confirmation of exactly which topics to
drop. Save the decision: every topic of the proposal not named by `--drop` is approved.

```sh
uv run python cloud/deploy.py scope-topics-set --owner <owner> [--drop <id> ...]
```

An owner who wants no filtering by topic approves every topic (no `--drop`). `scope-show` lists each topic
with its size, whether it is approved, and a few sample titles. The saved decision stays in force until
the owner saves another from a new proposal, for example after the store has grown a lot. A decision saved by
an earlier version of this tool (made per conversation) cannot be reused: `push` refuses it and says to run
`scope-topics` again.

## Step 3d: Settle the leftovers

From now on `push` assigns each in-scope segment to its nearest saved topic. A segment is a **leftover**, and
not pushed, when it has no vectors yet or lies far below its topic's median similarity (the topic's saved
threshold). That includes segments that were already outliers when the topics were grouped: nothing outside the
bulk of a topic is approved by the topic's approval.

```sh
uv run python cloud/deploy.py scope-leftovers --owner <owner> [--limit 50 | --all]
```

It prints the leftover totals (segments, conversations, text) and lists segments closest first, one per
conversation and title (`--all` lists every leftover segment instead, and ignores `--limit`), each with `segment` id, `unit_id`, title, origin, directory or project, where in the
conversation it sits, a short `excerpt`, `leftover_segments_in_conversation`, the nearest topic and the
`similarity` against the `fits_at` it would need. Tell the owner what they are, then save the owner's answers.
An id may name one segment or a whole conversation; a decision for a segment beats one for its conversation,
and both beat the topic assignment (a keyword or meaning rule still wins over any decision):

```sh
uv run python cloud/deploy.py scope-decide --owner <owner> --include <segment-or-unit_id> ... --exclude <segment-or-unit_id> ...
```

When the owner's answer covers a conversation's leftover segments as a whole, settle them in one decision
with the conversation's `unit_id`, without touching the conversation's other segments:

```sh
uv run python cloud/deploy.py scope-decide --owner <owner> --include-leftovers <unit_id> ... --exclude-leftovers <unit_id> ...
```

This saves a decision for each segment that is a leftover now; segments in a dropped topic stay dropped and
segments in approved topics stay in, which `--include <unit_id>` or `--exclude <unit_id>` (a decision for the
whole conversation) would override. A conversation with no leftover segment is refused. Leftover segments that
appear in it later are asked again.

Run `scope-leftovers` again after deciding. Later pushes only ever hold new leftovers; decided ones are not
asked again. When the leftovers keep growing, make a new proposal (Step 3c).

## Step 3e: Create the push-only identity

The daily push runs unattended, so it must not use the owner's SSO login (which expires) or anything that can
read the share. It runs as a **push-only IAM user** in the hosting account, with a long-lived access key held in
the macOS keychain. This code never creates the user or the key: an administrator of the hosting account does
these steps, then Step 4 and Step 6 check them. Placeholders: `<hosting-account-id>`, `<region>`,
`<staging-bucket>` (the `--staging-bucket` of `deploy`, or its default `clync-share-staging-<hosting-account-id>-<region>`).

1. Create the IAM user `clync-push-<owner>`: no console access, no groups, no managed policies.
2. Give it exactly this inline policy:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {"Effect": "Allow", "Action": "lambda:InvokeFunction",
        "Resource": "arn:aws:lambda:<region>:<hosting-account-id>:function:clync-share-<owner>"},
       {"Effect": "Allow", "Action": "s3:PutObject",
        "Resource": "arn:aws:s3:::<staging-bucket>/<owner>/push/*"}
     ]
   }
   ```

3. Create one access key for the user. On the owner's Mac, store it in the login keychain as the JSON a
   `credential_process` prints, without it touching a file or the shell history. The command asks for the secret;
   paste the one line:

   ```sh
   security add-generic-password -a "$USER" -s clync-push-<owner> -w
   # {"Version": 1, "AccessKeyId": "<access-key-id>", "SecretAccessKey": "<secret-access-key>"}
   ```

4. Add the profile to the owner's `~/.aws/config` (no secret in it):

   ```ini
   [profile clync-push-<owner>]
   region = <region>
   credential_process = security find-generic-password -s clync-push-<owner> -w
   ```

   The first unattended run may make macOS ask whether `security` may read the item; choose Always Allow once,
   at a logged-in desktop.

What this identity can do, and why that is all it can do:

- The share Lambda refuses it for everything except the three actions a push sends (`ingest`, `delete_units`,
  `delete_ranges`): it cannot `ask`, search, read a conversation or resolve a citation.
- It may put objects only under its owner's staging prefix.
- `deploy` adds one statement to the KMS key policy so that it may `kms:Decrypt` the owner's data key and nothing
  else, because a push encrypts with that key before it sends anything.

To rotate the key: create a second access key, replace the keychain item (`security add-generic-password -U ...`),
then delete the old key.

## Step 4: Deploy the hosting side

Deploy into the account the owner named, with an AWS profile for that account. `--push-user-arn` is the ARN of the
user from Step 3e (`arn:aws:iam::<hosting-account-id>:user/clync-push-<owner>`), which must exist before `deploy`:

```sh
uv run python cloud/deploy.py deploy --owner <owner> --region <region> --profile <hosting-profile> ...
```

`uv run python cloud/deploy.py deploy --help` lists every required flag; take their values from the
request and from the administrator of the database account, and ask the owner only for what neither
gave you. It prints the share Lambda ARN and the **share role ARN**.

The data-side deploy needs credentials for the account that holds the database, which the owner usually
does not have. If the owner is not an administrator of that account, send the administrator exactly this
and wait:

> Run `uv run python cloud/deploy.py deploy-data --owner <owner> --region <region> --share-role-arn <share-role-arn> ...`
> (`deploy-data --help` lists the database flags) in the database account, and tell me when it is done.

An administrator of that account runs it directly. `deploy` lets the asker account invoke the share Lambda
across accounts (a resource-policy statement for `--asker-account-id`, replaced if a later deploy names another
account); the Lambda's own account and role check stays the gate. `deploy-data` tags the db-proxy Lambda with
the owner and the share Lambda's ARN, which is how a reader finds the share (see [connect.md](connect.md)); an
earlier proxy gets its tags the next time `deploy-data` runs.

## Step 5: Push

```sh
uv run python cloud/deploy.py push --owner <owner>
```

`push` refuses to run without a scope and without a saved topic decision. It prints the scope it applied
and the counts, for example:

```text
Scope: origins=['claude_code'] path_prefixes=['/work/ao'] projects={} accounts={} deny_keywords=['Résumé'] meaning_deny=[('dating', 0.55)] topics_approved=3 topics_dropped=[3]
Units: 120 in scope, 40 out of scope (3 insights excluded for unknown provenance, 5 excluded whole by the keyword deny-list, the rest with every segment excluded), 0 units, 0 messages and 0 chunks of excluded segments removed from the cloud copy.
Segments: 410 of 450 pushed (9500000 of 10400000 characters, about 2375000 tokens); excluded: 6 by keyword, 4 by a meaning rule, 12 dropped by topic, 1 by decision, 2 held as leftover.
2 segment(s) lie far from every saved topic and are not pushed until reviewed: uv run python cloud/deploy.py scope-leftovers --owner alice
```

Report those numbers to the owner, and settle any leftovers (Step 3d). The first push of a large store takes a while; later pushes send only
what changed.

## Step 6: Turn on the daily push

After the first push succeeds, keep the share current without a manual step:

```sh
uv run python cloud/deploy.py daily-push-on --owner <owner> --push-profile clync-push-<owner>
```

Then tell the owner, in plain words, what it does and how to stop it:

- The daily `clync` sync (the launchd job `clync install` or `clync setup` installs, so it also starts again
  after a reboot or login) now ends by running `push --owner <owner>` once a day, after the sync. The dream pass
  is the owner's own option and not part of the share: it runs before the push when it is on, and a dream failure
  alerts and fails the job but never skips the push. The push is the same command as Step 5 with the same saved
  scope, topic decision and leftover hold, but it runs as the push-only profile from Step 3e.
- It sends only what changed, and anything new that falls outside the scope or in a dropped topic stays out.
- A push that fails (a deactivated key, a refused push, any error) raises the same alert as a failed sync and the
  job exits non-zero; the log is `scheduled.log` in the data home (`clync status` shows its tail). A push that
  finds the database cluster stopped, stopping or starting is skipped with a warning alert instead, and exits
  zero; the next push resumes from the last saved batch.
- Every push saves a summary in `share_last_sync_<owner>.json` in the data home and shows one line about it:
  what is in and out of scope, the leftovers held, and what was removed from the cloud copy.
  `uv run python cloud/deploy.py sync-report --owner <owner>` prints it as text: titles and origins of the
  conversations left out whole and of the held leftovers (the first 50 of each), never conversation text. Anything
  held or left out by a keyword, meaning or topic rule, or as a leftover, is marked as a possible false negative,
  so the owner can spot a conversation the rules took out by mistake.
- When a push holds leftovers it has not held before, an alert gives their number and the `scope-leftovers`
  command to review them (Step 3d). The push itself still succeeds.
- To stop: `uv run python cloud/deploy.py daily-push-off --owner <owner>`. A push by hand (Step 5) keeps working,
  as the owner's own profile.

`daily-push-on` refuses, with the same guidance as `push`, when there is no scope, no topic decision or no
deployment on this machine, and when the daily sync is not installed (`clync install`). It also refuses unless the
share was deployed with `--push-user-arn` and `--push-profile` signs in as exactly that user.

## Step 7 (optional): Customize your bot's stance & voice

Each owner can optionally store a private `persona/profile.json` (`stance_principles` + `voice_guide`) in
their own hosting account's S3 bucket so replies carry their reasoning habits and colleague-facing tone
(especially when extrapolating beyond exact past traces):

```sh
clync voice build [--samples <my-messages.md>] [--from-gh]   # distills locally from in-scope history only
clync voice edit [--draft]                                   # review/edit live S3 (or --draft) in $EDITOR and upload on save
clync voice show                                             # inspect what is currently uploaded
clync voice clear                                            # remove from S3
```

`clync voice build` reads only the owner's in-scope store (both distilled insights and sampled owner turns,
strictly after scope filtering so excluded topics never leak into the prompt) and runs headless `claude -p`
with `--no-session-persistence`. Because coding-agent prompts use an agent-command register rather than
colleague-facing prose, pass `--samples <file>` (a few of the owner's own Slack/email messages) or `--from-gh`
(recent GitHub comments) for a more faithful `voice_guide`.

## Reviewing asks and tracing Slack links

Every question answered by the owner's share or Slack bot is logged in the owner's private S3 bucket under
`asks/`, with an O(1) reverse index per Slack message under `asks/by-slack/<channel_id>/<ts>.json`:

```sh
clync asks [--limit 20] [--surface slack|mcp] [--full]
clync trace "https://<workspace>.slack.com/archives/<CHANNEL>/p<16digits>"
```

`clync trace` resolves the Slack permalink back to the exact S3 ask record (question, thread context, model,
whether persona was active, every retrieved snippet, and every citation handle) and resolves each citation
handle against the owner's share Lambda so provenance can be audited after the fact.

---

## Changing the scope later

Repeat Steps 1 to 3b (the owner confirms the new list; the saved topic decision and leftover decisions
stay), and Steps 3c and 3d when the owner wants a new grouping or leftovers are waiting, then:

```sh
uv run python cloud/deploy.py push --owner <owner>
```

The change is retroactive, down to the segment. On that push, every unit sent earlier that is now out of
scope is deleted from the cloud copy with its messages and chunks, and for a conversation that stays in scope,
the messages and chunks of each segment that is now excluded are deleted while the rest stays. The output
states how many were removed. The local push record (`pushed_ranges` in `cloud_<owner>.json`) keeps the message
ranges the cloud copy holds, so a segment included again later is sent again. Until that push runs, the cloud
copy is unchanged.

Citation handles issued by earlier `ask` calls are not removed. After a scope change they no longer
resolve to transcript text, but each still records the cited conversation's title and the asker's question.

## Handling errors

- **`no share scope for ...`**: run Steps 1 to 3.
- **`no topic decision saved for ...`** or **`... was made per conversation and cannot be used on segments`**:
  run Steps 3c and 3d.
- **Expired AWS SSO session** (a push by hand): have the owner run `aws sso login --profile <profile>`, then re-run.
- **The daily push alerts that the key or keychain item is refused:** check that the push user's access key is
  active and that the keychain item still holds it (Step 3e); the next daily run picks the push up.
- **`no cloud deployment state ...`**: Step 4 has not completed on this machine.

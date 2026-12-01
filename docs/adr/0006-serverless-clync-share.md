# ADR 0006 — Serverless per-owner `clync-share` over direct Lambda invoke

- **Status:** Accepted
- **Date:** 2026-11-23 (account layout revised 2026-11-25)
- **Scope:** Opt-in AWS serverless deployment for remote owner MCP access and read-only, live-redacted teammate Q&A (`share-client/`, `clync_cipher.py`, `cloud/`).

## Context

Users want an opt-in serverless AWS mode for `clync` with near-zero idle cost and two optional interfaces:
1. **Owner full MCP:** Remote read/search/citation-resolution over the owner's own archive.
2. **Read-only "ask this owner" MCP (`clync-share`):** Lets teammates ask work questions against the owner's archive without exposing verbatim transcripts, profanity/scolding, private non-work topics, or unmasked secrets, while providing opaque citation handles (`clync-<owner>-<rand>`) that only the owner can decipher back to raw transcript turns.

Shared dev databases are accessible to team admins, so storing plaintext transcripts or unpermuted sparse vectors (which reconstruct lexical tokens) in RDS is unacceptable.

The first layout also put the share Lambda, its decrypting role, and the owner's KMS key in the same shared account as the database. An account that many people administer cannot keep a decrypting role private: any of them can replace the Lambda code or assume its role. Encryption in the database is not enough while the decrypting identity lives there too.

## Decision

### 1. Three roles in two kinds of account

- **Hosting account (one per owner, the owner administers it):** the share Lambda (container image, no VPC), its role, the owner's KMS key, the staging bucket, Bedrock calls, and the tamper alert (`deploy`).
- **Data account (shared):** the Aurora cluster and one db-proxy Lambda per owner inside its VPC (`deploy-data`). The proxy runs all SQL (`cloud/store.py`, entry `cloud/dbproxy.py`) and returns ciphertext. Its role may connect to the database only as that owner's DB user and has no KMS permission; its resource policy admits only that owner's share role. The share Lambda has no database credentials and no VPC; it reaches the data only by invoking the proxy.
- **Asker account:** where teammates sign in. It may equal the data account. Askers invoke the share Lambda across accounts.

The trust boundary: **the owner's hosting account is the only place plaintext can exist.** The data account holds ciphertext only, so its administrators can delete or corrupt data but cannot read it. Anyone who administers the hosting account can read it, so that account is the owner's alone. A db-proxy Lambda replaces direct database access because the two accounts may sit in different AWS Organizations, which rules out sharing the database's subnets, and peering the networks would add an always-on network bill.

### 2. Transport & IAM authentication: direct `lambda:InvokeFunction` + SigV4 STS proof

Instead of ALB, API Gateway, Cognito, or bastion IP allowlists, clients invoke each owner's Lambda directly via `lambda:InvokeFunction`. Because Lambda invoke does not forward caller IAM identity inside the event payload, every call includes a fresh (<90 s) **SigV4-signed `sts:GetCallerIdentity` request**. The Lambda replays that signed request to AWS STS (~95 ms) and checks:
- **Owner mode (`ENABLE_OWNER_MCP`):** Caller `aws:userid` is in `CLYNC_OWNER_USER_IDS`, from any account.
- **Push mode:** Caller `aws:userid` is in `CLYNC_PUSH_USER_IDS` (the push-only IAM user the daily push runs as). It may call `ingest`, `delete_units` and `delete_ranges` and nothing else.
- **Read-only ask mode (`ENABLE_SHARE_MCP`):** Caller account is `CLYNC_ASKER_ACCOUNT_ID` and the caller ARN matches `CLYNC_ALLOWED_ROLE_PREFIXES` (e.g., team PowerUser / Admin SSO roles), or the caller is the owner.

### 3. Compute & embedder: 10,240 MB arm64 ECR Container Image Lambda

Lambda CPU embedding benchmarks showed S3-to-RAM zip Lambdas hit a ~6 s S3 download floor and +500 MB RAM overhead across memory tiers. A **10,240 MB arm64 ECR container image** baking ColBERT-stripped `gpahal/bge-m3-onnx-int8` (`542.55 MB`) with `onnxruntime==1.32.0` (1.21.0 crashes on arm64 Firecracker `cpuinfo`) achieves **3.8 s p50 / 5.4 s p95 cold**, **38.8 ms p50 / 43.3 ms p95 warm**, **17% peak RAM**, and **~$0.075/mo** idle ECR storage.

### 4. Storage & lite cipher (`clync_cipher.py`)

Each owner has an isolated schema (`clync_<owner>`, IAM-authenticated `rds_iam` role used by that owner's db-proxy) inside a separate database `clync` on the shared dev Aurora PostgreSQL 17 cluster (keeping it out of nightly app-DB dumps). Before data leaves the owner's laptop:
- **Key management:** One KMS CMK per owner in the hosting account (`$1.00/mo`) with **no account-root policy statement**; `kms:*` requires the owner's SSO `aws:userid`, and `kms:Decrypt` is granted only to the owner's SSO `aws:userid`, the owner's Lambda execution role, and the push-only user (for the owner's data key alone).
- **Text & metadata:** AES-256-GCM with AAD bound to `<table>:<id>` (`chunks`, `messages`, `units`, `citations`).
- **Dense vectors:** Multiplied by a per-owner deterministic 1024×1024 orthogonal matrix $Q$ ($Q^\top Q = I$), preserving cosine similarity and `halfvec(1024)` HNSW rankings while hiding raw coordinates.
- **Sparse vectors:** Per-owner bijective permutation over the 250,002 XLM-R token IDs, preserving inner products and `sparsevec` HNSW rankings while preventing lexical token reconstruction.
- **Facets:** Domain-separated HMAC-SHA256 digests (`source`, `repo`, `project`, `sender`, `lang`).
- **Share scope:** `push` sends only units inside the owner's confirmed scope (allowed origins, directory prefixes, per-origin web-chat accounts and projects, and a keyword deny-list; insights only when every source unit is in scope), filtered before encryption, and deletes previously pushed units that fall out of scope (`docs/share.md`).
- **Bulk push:** Encrypted gzipped NDJSON batches upload to a per-owner prefix in a 1-day-lifecycle S3 staging bucket and are ingested by the owner's db-proxy through presigned URLs the share Lambda issues, then deleted by the share Lambda.

### 5. Query-time redaction & opaque citation handles

Verbatim text is decrypted only in Lambda RAM during a query (never pre-paraphrased at ingest, preserving full recall resolution). For `ask`:
1. The Lambda verifies Bedrock model invocation logging is **OFF** in the configured Bedrock region (`--bedrock-region`, chosen because its invocation logging is off) before every call and fails loud if enabled.
2. It calls the configured Bedrock model (`--bedrock-model-id`) to synthesize a non-verbatim, redacted answer citing temporary slots `[S1]`, `[S2]`.
3. Each cited slot is replaced with a fresh random opaque handle `clync-<owner>-<12-hex>`, whose mapping to `(unit_id, chunk_id, msg_idx, caller_arn, question)` is stored AES-GCM encrypted in `citations`. Only the owner can call `resolve_citation` to rehydrate the underlying raw turns.

### 6. Tamper-evident alerting

In the hosting account, an EventBridge rule watches CloudTrail for unexpected `kms:Decrypt` (outside the owner's Lambda role and owner `aws:userid`), `kms:PutKeyPolicy` / `ScheduleKeyDeletion` / `DisableKey`, `lambda:UpdateFunctionCode` / `UpdateFunctionConfiguration`, `events:DisableRule` / `DeleteRule` / `RemoveTargets`, `logs:DeleteSubscriptionFilter`, and `bedrock:PutModelInvocationLoggingConfiguration`. A lightweight alert Lambda emits a structured `ERROR` JSON line (`@event:clync_tamper_alert`), which `--log-forwarder-arn` can subscribe to an existing CloudWatch Logs forwarder for alerting.

### 7. Zero-install client onboarding (`clync connect` / `share-client/`)

The Lambda ARN names the owner's hosting account, not the account the caller signs in from, so the client takes that account as `--caller-account <id>` (default: the ARN's own account, for the owner connecting to their own share).

- Existing `clync` users run `clync connect <lambda-arn> --caller-account <id>` (or `/clync-connect <lambda-arn> from AWS account <id>`), which auto-selects the matching AWS profile for that account from `~/.aws/config`, executes a live IAM handshake, saves `$CLYNC_DATA_HOME/shares.json`, and exposes the connected endpoints inside `mcp_server.py`.
- Teammates without `clync` installed run the lightweight `share-client/` package (`mcp` + `boto3` only, zero PyTorch/Postgres):
  ```sh
  uvx --from "git+https://github.com/joy13975/clync#subdirectory=share-client" \
    clync-share connect <lambda-arn> --caller-account <id>
  ```

## Consequences

- Steady-state idle cost is **~$1.09/mo per owner** ($1.00 KMS CMK + ~$0.075 ECR image + ~$0.01 S3 bucket).
- The db-proxy Lambda idles at $0, so the per-owner cost is unchanged.
- Plaintext readability is bounded by who administers the owner's hosting account, not by the shared data account. Protection there is **tamper-evident**, not hardware-enclave tamper-proof: an administrator who modifies the Lambda or key policy to read ciphertext triggers a loud CloudTrail tamper alert. The db-proxy is not watched, because it never holds a key.
- Deployment takes two steps with two sets of credentials: `deploy` in the hosting account first (it prints the share role ARN), then `deploy-data` in the data account.
- Every taggable resource carries `Component`, `Owner`, and any `--tag KEY=VALUE` pairs (for example a cost-allocation tag); log groups keep 90 days.

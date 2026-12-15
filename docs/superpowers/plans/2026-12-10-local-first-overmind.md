# Local-first Overmind Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the offline trace-to-training-to-deployment workflow while preserving cloud mode.

**Architecture:** Reuse the existing service boundaries, database admission and lifecycle records. Pin each job to an explicit provider; local adapters implement the same public contracts without invoking Modal or remote inference.

**Tech Stack:** Python/Django, DRF, Celery, PostgreSQL, Temporal, existing Unsloth/PEFT assets, local OpenAI-compatible endpoint, persistent filesystem.

**Spec:** `docs/superpowers/specs/2026-12-10-local-first-overmind.md`

## Global Constraints

- No cloud credentials or fallback in local-only mode; no fake keys.
- Preserve existing cloud behavior and pinned jobs; no destructive migrations.
- Local default is exact allowlisted ID; Research relay, Responses and decision protocols are distinct.
- At most one owning GPU attempt per device; reconcile unknown outcomes before retry.
- No activation without verified artifact, held-out evaluation and serving readiness.
- Report only measured capabilities; use native test commands and high-level seams.
- Commit/push only on explicit request, per AGENTS.md.

## Review Focus

- Misconfigured endpoint or redirect must not leak input.
- Unsupported Responses/decision protocol must fail clearly, never silently translate.
- Concurrent dispatch and stale lease after restart must not duplicate jobs.
- Partial or corrupt checkpoint must never authorize pruning or deployment.
- Failed gate or readiness must leave incumbent and existing cloud job intact.

## Task 1: Local default chat routing

Files: `overbae/core/model_registry.py`, `overbae/core/llms.py`, `overbae/services/llm_context.py`, `overbae/services/judging/funnel.py`, `tests/test_local_llm_contract.py`, `.env.example`, `README.md`.

Interface: `local_default_model() -> str | None`; `model_chain(task: TaskType | str) -> list[str]`; existing `resolve_model`, `call_llm`, `call_llm_tools`, `stream_llm_tools` signatures unchanged. Local default is selected only for chat tasks; `local/` identity remains in selection and judge provenance. Unknown local limits are returned without external catalog access.

- [x] Add tests for default structured call without cloud key, local judge selection, invalid/unlisted default, unchanged Workshop and Research chain, explicit cloud routing, and unknown local context without network access.
- [x] Run `uv run --no-sync pytest -q tests/test_local_llm_contract.py` and observe failures on new cases.
- [x] Implement registry selection and default transport, local judge family, local context bypass; document environment.
- [x] Run `uv run --no-sync pytest -q tests/test_local_llm_contract.py tests/test_llms.py tests/test_model_registry.py tests/test_llm_deadlines.py`; Ruff and diff checks.

Evidence: 4 intended failing cases before implementation; 45 focused tests passed after implementation, including existing cloud transport and deadline contracts. Ruff and diff checks passed. The cloud startup gate was deliberately not removed.

## Task 2: Provider protocol and capability integration

Files: `overbae/core/decisions.py`, `overbae/services/workshop_agent/model_stream.py`, `overbae/services/research_runtime.py`, `overbae/services/model_catalog.py`, relevant tests for Workshop, Research, System One. Verify SAP's public wire contract before selecting its adapter. Add capability declaration for chat, structured output, tools, Responses and decisions, with separate Research relay integration; do not infer capability from a model name.

- [ ] Contract tests: unsupported protocol rejects before outbound call; local compatible Responses and typed decision round-trip; explicit cloud adapters unchanged; credentials never enter model records.
- [ ] Implement capability-based selection and transport adapters, preserving typed probability validation and provenance. Use native runtime and local Temporal where supported.
- [ ] Run owning targeted tests and real protocol smoke; record unsupported models.

### Task 2a: Protocol enforcement (bounded slice, 2026-12-10)

- [x] Declare implemented local transport protocols, reject unsupported Workshop Responses, typed decisions and Research relay before provider dispatch/admission.
- [x] Preserve retained Workshop request identity and reject incompatible retained requests even after a configuration change.
- [x] Add contract tests for local refusals and run adjacent cloud regressions with isolated PostgreSQL.

Evidence: `TEST_POSTGRES_PORT=<isolated-port> .venv/bin/pytest -q tests/test_local_llm_contract.py tests/test_llms.py tests/test_model_registry.py tests/test_llm_deadlines.py tests/test_workshop_conversation.py tests/test_research_runtime.py -k 'not historical_contract_restore'` — 139 passed, 1 deselected in 104.46s; exit 0. The two pre-change pytest runs and a direct pre-change import probe timed out under host I/O pressure, so a witnessed red-green cycle is not established. The post-change direct protocol check, Ruff, and diff check passed; Deslop remained at 134 existing findings. No live services, model training, or deployment were changed; test DB was isolated. Local capabilities are transport capabilities, not a guarantee that an individual model implements tools/structured output correctly. Shared AI Providers source exposes an authenticated Atomic OpenAI-style chat listener (Workbench `server-activity.test.ts`) and runtime routes; no compatible Responses or typed-decision wire contract was established. No adapter selected or live smoke run. Remaining Task 2: independently verify and integrate compatible provider protocols, including Research relay and typed-probability provenance. Existing MCP surface/schema is unchanged; enforcement is in shared/internal services and no new MCP action is needed.

### Task 2b: Opt-in Workshop Responses transport (isolated)

- [x] Opt in each compatible allowlisted local model. Retain its prefixed identity and remove the prefix only on the wire.
- [x] Reuse the OpenAI Responses SDK. Do not route local requests through a proxy, redirect, or cloud fallback.
- [x] Verify routing, streamed text, reasoning summaries, tools, exact returned model and retained identity using a real loopback HTTP Responses fixture and the existing OpenAI SDK. Verify 404, 307 and model mismatch do not reach the cloud listener; verify local identity persists across turns and cloud selection remains unchanged.

Evidence: initial isolated red/green: one failing local Responses case, then 36 passing owning tests. Expanded contract run: two failures (wrong-model response accepted and local context routed to cloud after changing the configured model), four passes. After correcting both, `python -m pytest -q tests/test_workshop_conversation.py tests/test_workshop_agent.py tests/test_research_workshop.py tests/test_local_llm_contract.py tests/test_model_registry.py tests/test_llms.py tests/test_llm_deadlines.py tests/test_research_runtime.py` on disposable PostgreSQL: 188 passed in 129.02s (exit 0), one database-teardown warning; the disposable container was removed. Ruff, test-seam, coverage-map and diff checks passed; Deslop remained at 134 existing findings. Existing cloud routing tests remained green. The local route requires an explicit capability allowlist and trusted stable endpoint; it is not automatic model compatibility detection. No public REST/MCP schema change; Workshop uses its existing shared service.

No real model was exercised. Shared AI Providers source at 12417cc (with existing staged edits) exposes the Atomic chat listener via `lib/atomic.ts` and `apps/workbench/test/server-activity.test.ts`; the `openai-responses` agent configuration declaration in `lib/atomic-adapter.ts` is not evidence that its gateway serves Responses. It is not selected for this adapter. Real-provider smoke, typed decisions, and the Research relay remain open. API startup still requires its existing cloud configuration.

### Task 2c: Explicit native choice-decision transport (2026-12-11)

- [x] Inspect Shared AI Providers at 12417cc and the existing native decision-serving contract (`modal_shared/serving/decision_http.py`, `overbae/modal/modal_decision_serving.py`). No SAP typed-decision route established; do not route native decisions through its chat adapter.
- [x] Add an independent `OVERMIND_LOCAL_DECISION_URL`, `OVERMIND_LOCAL_DECISION_MODELS` allowlist and optional `OVERMIND_LOCAL_DECISION_API_KEY`. Explicit `decide(model="local/<id>")` calls the native `/systemone` choice protocol, preserves canonical model provenance, validates complete question coverage and probabilities, and refuses wrong identities, redirects and provider errors without retries or cloud fallback.
- [x] Keep cloud benchmark transport and defaults unchanged. Disable local result reuse until immutable provider/model identity is available; retain unknown local token usage as unknown. Do not route local requests through the OpenRouter billing meter.
- [x] Verify loopback wire contract and cloud regressions in a separate worktree and disposable PostgreSQL/Redis. Red: 6 failed, 1 passed; missing-usage regression: 1 failed. Final: 49 passed in 16.20s; exit 0. Two warnings: single-label confusion matrix in pinned-judge test and one remaining DB session at teardown. Both disposable containers removed. Ruff, diff check, coverage map and test-seam checks passed. Deslop: 134 findings both before and after; only existing tests-directory count changed from 362 to 363.

Final command: `python -m pytest -q tests/test_local_decision_contract.py tests/test_local_llm_contract.py tests/test_model_registry.py tests/test_systemone_criteria.py tests/test_kev_decision.py tests/test_openrouter_benchmark.py tests/test_eval_judge_pinning.py tests/test_model_meter.py` with isolated `TEST_POSTGRES_PORT` and `TEST_REDIS_URL`. No native model weights were loaded. Loopback fixture validates protocol, not probability calibration or specific engine compatibility. No public schema or MCP tool change; internal service only. Local capacity scheduling and endpoint/release pinning remain open. The existing public System One gateway, judge policy (including its existing generative fallback), evaluation model selection and Research relay are unchanged; they must opt into the native local path deliberately, with fail-closed semantics for an explicitly local selection. Do not mark Task 2 complete.

### Task 2d: Native local judge and evaluation selection (2026-12-11)

- [x] Add explicit `OVERMIND_LOCAL_DEFAULT_DECISION_MODEL` selection. Freeze the selected native model in new runs and benchmark suites; retained cloud runs and suite explanation ordering are unchanged.
- [x] Capability classification uses the selected native provider, fails closed on low confidence, provider errors and revoked model capability, and bypasses unpinned local result caches. Local evaluation and trajectory explanations never dispatch to a generative model. Successful local score metrics retain exact model identity, native probabilities, confidence and usage.
- [x] Verify against real loopback System One responses and isolated PostgreSQL/Redis. Initial red: five failures. Additional red: three failures (missing score provenance, trajectory explanation crash, cloud suite explanation ordering). Final broader run: 68 passed in 83.72s, three warnings; after constructor-only architecture-lint cleanup, focused rerun: 16 passed in 18.03s, three warnings. Cloud classification under normal locmem settings: 20 passed in 2.36s. The initial Redis-global run had 16 cloud classification failures also reproduced on the unchanged Task 2c baseline (16 failed, 4 passed): those tests expect the generative fallback triggered by unavailable native capacity. Do not change cloud behavior to satisfy that test configuration. Ruff, formatting, coverage-map, test-seam and diff checks passed; Deslop 134 existing findings, no new findings. Disposable containers removed.

Commands: `python -m pytest -q tests/test_local_decision_contract.py tests/test_local_llm_contract.py tests/test_eval_judge_pinning.py tests/test_model_registry.py tests/test_experiment_assets.py` (isolated Redis/PostgreSQL); after cleanup `python -m pytest -q tests/test_local_decision_contract.py tests/test_eval_judge_pinning.py`; `env -u TEST_REDIS_URL python -m pytest -q tests/test_capability_task_type.py`. Warnings: single-label sklearn confusion matrices and a remaining database session at teardown. No real model inference, live services, push or deployment. No public API or MCP tool schema change; shared services select the model. Local choice probabilities are fixture-verified, not calibrated. Existing live trace passes do not acquire an immutable endpoint/release identity; endpoint pinning and local capacity scheduling remain open. Public System One gateway and Research relay remain open. API startup remains cloud-dependent.

### Task 2e: Public native System One gateway (2026-12-11)

- [x] Route explicit `local/<id>` on the existing authenticated `POST /api/v1/systemone` to the independent native decision endpoint. Require existing project selection before dispatch; enforce the decision allowlist independently of chat configuration. Missing configuration and provider errors fail closed. Reuse the local HTTP transport, exact model identity, disabled redirects and ambient proxies. Do not charge the cloud ledger or require paid credits for this local route.
- [x] Validate complete question coverage and native choice, noul, and score answers. Reject wrong labels/types, malformed probabilities, inconsistent scores and wrong model identity. Return only the existing canonical response fields; preserve reported usage without inventing zeros. Explicit cloud requests continue through the existing metered path.
- [x] Verify real loopback HTTP through the authenticated API. Red: 10 failed, 15 deselected in 36.76s (missing local route). Broader regression: 76 passed, 1 skipped (optional torch), 2 warnings in 26.48s. Final gateway checks: 12 passed, 15 deselected in 12.76s. Coverage includes three decision types, invalid results, redirect, rate limit, service failure, missing configuration, unauthenticated and cross-project denial, zero-credit local inference, unknown usage, and unchanged cloud billing. Ruff, test-seam, coverage-map and diff checks passed. Deslop: 134 existing findings, no new findings. Disposable PostgreSQL and Redis removed.

Commands: `python -m pytest -q tests/test_local_decision_contract.py tests/test_local_llm_contract.py tests/test_model_registry.py tests/test_systemone_criteria.py tests/test_serving_args.py tests/test_openrouter_benchmark.py` with isolated PostgreSQL/Redis; final `python -m pytest -q tests/test_local_decision_contract.py -k 'public_native_gateway or public_cloud_systemone'`. Warnings were a single-label confusion matrix and DB teardown sessions. No live-service journey was run; no GPU, paid inference, deployment or push. The API route/schema and MCP tools are unchanged (CLI-guided: agents invoke the existing authenticated native inference protocol directly with the operator-provided ID). Model discovery and training catalogue are not extended; no claim of actual engine compatibility or calibration. Research relay, immutable endpoint/release identity and local capacity scheduling remain open. Do not mark Task 2 complete.

### Task 2f: Local Research relay (2026-12-12)

- [x] Select an explicit Research-compatible local model independently of the general chat default. Pin the saved agent model and bind the local model identity to the signed relay key. Preserve the existing lease, project authority and model-call admission journal.
- [x] Reuse the local OpenAI-compatible chat transport for nonstreaming and streamed tool calls. Validate wire model and generation identity, require a terminal choice, preserve unknown token usage, refuse redirects and cloud fallback, and exclude local inference from cloud billing. Existing cloud relay routing and charges are preserved.
- [x] Focused verification: initial red 7 failed, 71 deselected; first green 12 passed, 66 deselected; resumed final gate 15 passed, 66 deselected in 56.20s (exit 0), including missing usage and retargeting rejection. The broader 171-case run hit its 150-second timeout without a final result; do not claim that suite passed. Focused command: `python -m pytest -q tests/test_research_runtime.py -k 'local_research or metered_relay or relay_call_over or relay_refuses or local_pinned_research'` with disposable PostgreSQL/Redis. No changes to public API or MCP contracts; internal SDK relay only. No real OpenHands runner, GPU, or paid inference was exercised. The SDK consumes the SSE terminator; the relay verifies terminal choices but does not independently attest the raw `[DONE]` marker. Endpoint/release pinning, capacity scheduling, other cloud-dependent Research tools, actual engine qualification and credential-free startup remain open. Protocol transport implementation is complete; platform qualification is not.

## Task 3: Artifact storage and local training preparation

Files: proposed `overbae/services/local_artifacts.py`, `overbae/services/training_preparation.py`, `training_transfer.py`, `finetuning_checkpoints.py`, model/migrations if needed, `tests/test_finetuning_checkpoints.py` and new behavior tests.

Interface: local store `publish(project_id, job_id, source, expected_digest) -> manifest`, `verify(project_id, job_id) -> manifest | None`, `open_verified(project_id, job_id) -> binary stream`; manifest stores relative object identity, bytes, digest and format, never absolute user path. Preparation returns the existing pinned dataset/processor receipt.

- [ ] Red: partial publish, invalid checksum, unauthorized read, replay, changed recipe, exact data selection.
- [ ] Implement atomic publication and tenant-scoped restore/download; integrate local preparation using upstream tokenization and data checks. Preserve Modal archive path.
- [ ] Green: artifact/prepare tests and API tenancy tests, actual restore with hash equality.

### Task 3a: Immutable local checkpoint byte store (2026-12-12)

- [x] Implement `LocalArtifactStore(root)` with explicit project/job UUIDs, an opaque relative checkpoint identity and versioned size/SHA-256 manifest. Copy in bounded chunks into a private staging directory, fsync contents and metadata, then publish the complete directory with same-filesystem POSIX rename. A competing publication cannot replace a nonempty published directory. A matching retry verifies the existing bytes and syncs the parent directory before returning; a conflicting digest fails closed.
- [x] Verify the exact open file descriptor before returning it for restoration. Missing artifacts are distinguished from invalid publications; incomplete manifests, digest/size mismatch, missing files, symlinked files and directories, and invalid UUIDs fail closed. A different project UUID does not resolve the original job's bytes. Test actual byte restoration, concurrent conflicting publication, invisibility while writing, interruption and replay.
- [x] Red: nine missing-module errors (store not implemented); initial green: nine passed. Additional red: one failure and two passes (incomplete manifest). Final: 12 passed in 2.74s using `python -m pytest -q tests/test_local_artifacts.py`. Ruff, coverage-map, test-seam and diff checks passed. Deslop retains 134 existing findings; existing directory widths increased by one each for the new service and test.

Storage assumes an operator-owned POSIX filesystem and trusted writers; a published manifest is not an independently trusted signature. The byte store does not validate ZIP contents, weights, recipe or model release, authorize external callers, or protect against an OS principal that can rewrite the root. Future callers must bind a trusted digest and validate checkpoint contents before promotion. No production root chosen, no backend activated, no changes to existing Modal archives, no API or MCP surface yet. Task 3b must integrate durable job identity, authenticated retrieval and local preparation, reuse upstream preprocessing, and prove recipe/row selection. Do not mark Task 3 complete.

### Task 3b: Job-bound checkpoint publication and retrieval (2026-12-12)

- [x] Retain an explicit local archive intent against the durable job, exact requested recipe fingerprint and expected digest before publishing bytes. Null size means pending; verified byte size marks completion. Matching retries recover the same intent, changed recipe or digest conflicts. Storage backend is separate from compute provider; no local training provider is enabled. Existing Modal/S3 jobs without a local intent and the Modal retention gate are unchanged.
- [x] Reuse authenticated checkpoint metadata and existing CLI/Console link transfer. Local links are signed, time-bounded bearer capabilities tied to project, job, deployment, issuer, API key and digest/recipe. Recheck user membership, project state, API-key scope/IP/expiry/revocation and the retained digest before streaming; refuse insecure development signing keys and mismatched receipts. Use the existing async stream bridge under ASGI. No new public JSON or MCP contract; CLI-guided existing checkpoint download resource remains applicable.
- [x] Red: 7 missing-publication failures, then 41 passed across checkpoint API, byte store and Modal retention. Additional red: insecure signing accepted (1 failed, 3 passed). Final: 45 passed in 10.94s, `python -m pytest -q tests/test_finetuning_checkpoints.py tests/test_local_artifacts.py tests/test_modal_volume_retention.py`, disposable PostgreSQL/Redis. Checks cover byte-exact download, signed-link expiry/tampering/revocation, project-key scope, pending intents, recipe conflicts, same-size disk corruption and rewritten disk manifests, and ASGI streaming. No live database or training launch.

Migration replay with `--migrations` and `makemigrations --check --dry-run` passed 2 tests in 56.80s on disposable PostgreSQL. The standalone management command timed out; the check ran in the hermetic pytest environment. All applicable pre-commit checks passed; Deslop reports 134 existing findings.

The new archive intent table does not qualify ZIP contents or model weights, or make local training runnable. Require explicit persistent storage configuration, a strong non-default Django signing key, HTTPS and redacted URL query logs before deployment. Link possession permits retrieval while the issuing identity remains authorized, like a presigned object URL; do not expose it to logs or analytics. Local preprocessing and exact row selection, weight/reload qualification, and real storage deployment remain open. Do not mark Task 3 complete.

### Task 3c: Offline CPU preprocessing adapter (2026-12-12)

- [x] Add an explicit internal local chat/SFT preparation service and separate CPU worker executable. Use existing dataset contract checks, exact pinned cells, upstream `preprocess.run` and `pretok_row`, local-only tokenizer loading with remote code disabled, and no GPU dispatch or cloud fallback. Preserve the Modal preparation implementation.
- [x] Bind preparation identity to selected cells, model, tokenizer files, context, processor and training code, data format, local adapter/worker, and package versions. Stage privately, publish by atomic directory rename, and check retained file digests on replay. Reject incompatible rows without publishing usable token files or shards.
- [x] Final verification: initial missing-service red: 3 failures. Real synthetic fast-tokenizer fixture passed 3 tests in 31.37s with Transformers 5.24.0 and Tokenizers 0.23.3 after correcting the template for the upstream Qwen content-parts normalization. Extra permission and over-context red tests were blocked by Temporal startup failure and a 120-second suite timeout, so no completed red was observed for those assertions. After the privacy/shard cleanup and identity strengthening, all 31 tests passed in 154.66s (exit 0): `python -m pytest -q tests/test_local_training_preparation.py tests/test_training_artifact_streaming.py tests/test_sft_preparation_process.py`, with `TEST_LOCAL_PREPARATION_PYTHON` explicitly set and disposable PostgreSQL/Redis. This includes four local preparation cases, existing exact selection behavior, and preprocessing process checks. Ruff, coverage-map, test-seam, and diff checks passed; Deslop reports 134 existing findings.

Operator-supplied snapshots and CPU runtime are trusted; no real model tokenizer, weight or package-byte qualification, OS-level network sandbox, crash-durable fsync protocol, native decision preparation, job-bound selection receipt or local GPU execution yet.

### Task 3d: Exact job-bound row selection (2026-12-14)

- [x] Share the existing train/validation split, JSONL export and validation path with Modal. Reuse `modal_shared.training_data.write_selection` and `materialize_files` for exact row keys, ordering, duplicates, checksums and grouping.
- [x] Materialize only an awaiting-launch job without a remote ID. Verify its project, saved recipe fingerprint, current train and validation cells/configuration and the retained local preparation receipt before selecting tokens. Stage privately and atomically publish a job-scoped directory containing ordered keys, tokens, split metadata and file hashes. Replays verify the same binding and file hashes; they cannot silently select a new preparation. Recheck the job under a lock before publication. No job status, dispatch or public API changes.
- [x] Red: two missing-service failures in 92.64s; green: two passed in 21.07s. Regression: 37 passed in 27.67s across `tests/test_local_training_preparation.py`, `tests/test_training_artifact_streaming.py`, `tests/test_finetuning_checkpoints.py`, `tests/test_finetuning_split.py`, and `tests/test_finetuning_new.py::TestFinetuningMaterialisation`. Disposable PostgreSQL/Redis and a real offline synthetic CPU tokenizer; no GPU or live services.

This is an internal materialization contract, not a local training provider. The preparation receipt is supplied by a trusted internal caller, and the selection receipt and files share a trusted POSIX root. The first selection uses the existing dataset split policy; the published result retains that selection rather than recalculating on replay. A future local scheduler must pin the selection receipt durably before execution, reconcile interrupted publication, and qualify actual tokenizer/model weights and reload. Do not mark Task 3 or Task 4 complete.

## Task 4: Durable CUDA execution and admission

Files: `overbae/services/finetuning_runner.py`, `training_submission.py`, `training_cancellation.py`, `overbae/tasks/finetuning.py`, `overbae/models/finetuning.py`, training catalog; proposed local worker and GPU lease domain modules, migrations and `tests/test_finetuning_lifecycle.py`.

Interface: existing `BaseFinetuningRunner.submit/poll/cancel`; local runner registered as `local`, persistent attempt ID and fence, immutable backend selection. Device lease acquired transactionally; heartbeat expiry triggers reconciliation, not immediate lease theft. Only registered local recipes selectable.

- [x] Check the abstract bounded lifecycle using `docs/superpowers/specs/models/LocalTrainingLifecycle.tla` and its configuration (704 distinct states, zero invariant violations).
- [ ] Extend the model with actual worker fencing and restart semantics and add behavior tests for concurrent admission, restart, lost acknowledgement and cancel/worker exit.
- [ ] Implement local runner, process ownership, pinned preparation and metrics, cancellation, checkpoint handoff; reuse actual SFT assets and compatible cached CUDA stack.
- [ ] Run focused lifecycle/preparation tests and migration checks; run one real PEFT job with peak GPU memory and cleanup measurement.

## Task 5: Local serving and promotion

Files: `overbae/services/deployment.py`, `model_activation.py`, `inference_client.py`, `finetuning_eval.py`, `tests/test_inference.py`, activation/benchmark tests.

- [ ] Red: corrupted checkpoint, failed evaluation, readiness timeout, stale activation and rollback; cloud deployed model still routes as before.
- [ ] Implement local serving readiness and stop operations against verified engine; use existing activation service and immutable evaluation record. Missing evidence is not a pass.
- [ ] Green: deployment and activation tests, real trained adapter reload and completion, held-out comparison and rollback.

## Task 6: Cloud-free boot and vertical conformance

Files: `overbae/settings.py`, `.env.example`, `docker-compose.yml`, native sandbox/research runtime configuration, shared REST/MCP service entry points, generated client if schemas change, `tests/journeys/` and SDK tests.

- [ ] Red: local profile boots with blank cloud credentials and network egress denied; unsupported features reject; cloud mode still requires its configured keys.
- [ ] Implement conditional validation based on actually registered capabilities, native defaults for local profile and disabled remote telemetry; retain cloud profile semantics.
- [ ] Verify real trace ingest → dataset → training → eval → activation → inference → rollback, with fault injection and API/MCP/CLI/Console evidence. Run `make test-journeys`, affected backend/SDK/Console checks and existing cloud CI. Use isolated services; never stop unrelated workloads.
- [ ] Record measured benchmark, GPU release, logs, hard limits and exact outstanding gaps; verify `git diff --check`, Ruff, Deslop baseline and review before integration.

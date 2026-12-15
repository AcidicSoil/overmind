# Local-first backend migration

## Baseline and evidence (2026-12-10)

Upstream revision: `ef2abdb0` (Add Base Labs decision models #413).
Existing local-first stash is preserved; its patch targets an older revision.
The upstream platform was not running. Compose configuration validated.

| Boundary          | Baseline                                                                                 | Current change                                                                                                                  |
| ----------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Internal chat     | OpenRouter model registry and transport                                                  | Explicit `local/` provider route; opt-in local default for chat tasks and judges; no redirects, ambient proxy or cloud fallback |
| Gateway           | Deployed Modal models and opt-in frontier proxy                                          | Operator allowlist, authenticated local requests and SSE model identity                                                         |
| Typed decisions   | Dedicated System One transport                                                           | Unchanged; needs a separate compatible decision backend                                                                         |
| Workshop/Research | Responses API / OpenRouter; local sandbox, Docker and Temporal available                 | Unchanged                                                                                                                       |
| Training          | `BaseFinetuningRunner`, only Modal registered; preparation and transfer coupled to Modal | Unchanged                                                                                                                       |
| Artifacts         | Modal volumes and S3 mounts; S3 presigned download                                       | Unchanged                                                                                                                       |
| Deployment        | Modal worker and release contracts, durable activation                                   | Unchanged                                                                                                                       |
| Startup           | Requires OpenRouter, Modal, AWS, HF and inference credentials                            | Unchanged; do not claim offline startup yet                                                                                     |

Focused regression verification (isolated pgvector Postgres 16 with a loopback port):

```sh
TEST_POSTGRES_PORT=<isolated-port> uv run --no-sync pytest -q \
  tests/test_local_llm_contract.py tests/test_llms.py \
  tests/test_model_registry.py tests/test_completions_api.py tests/test_llm_deadlines.py
```

Observed: **123 passed in 18.57 seconds**. Ruff and Compose config passed.
Deslop Python: 134 findings on upstream and 134 on the changed tree; the already
wide tests directory grew from 361 to 362 entries, with no new finding category.
The test database was removed. No full-suite or cross-surface certification.

Live Ollama smoke: an existing `qwen3.5:4b` model returned `{"answer":"OK"}`
through `call_llm`, with cloud inference keys removed after test Django setup.
Elapsed 39.58 s, 226 reported completion tokens. Streaming did not complete
before the outer 110 s timeout. GPU readings: 2584 MiB before, 2593 MiB after
structured completion, 2591 MiB after the attempt; Ollama reported zero resident
models afterward. Those snapshots do not establish CUDA execution or peak VRAM.
The smoke script and logs are `/tmp/overmind-local-inference-smoke.py` and
`/tmp/overmind-local-gpu.log` on the test host. It is not a training benchmark.

## Local default routing follow-up (2026-12-10)

`OVERMIND_LOCAL_DEFAULT_MODEL` selects an exact allowlisted local model for chat-completions tasks and generative judging. Invalid or unlisted defaults fail closed. Local context limits remain unknown without querying the cloud catalog. Research relay, Workshop Responses and typed decisions remain separate contracts. Four new cases failed before the fix; 45 focused transport, model registry, judge and deadline tests passed afterward (5.55 s). Actual deployment configuration remains unchanged.

The full [specification](superpowers/specs/2026-12-10-local-first-overmind.md) and [implementation plan](superpowers/plans/2026-12-10-local-first-overmind.md) supersede this remaining-work summary. The bounded lifecycle model checked 704 distinct states with no invariant violations; this is design evidence, not a running local trainer.

## Protocol enforcement follow-up (2026-12-10)

At the Task 2a checkpoint, explicit local chat models fail closed at Workshop Responses selection and replay, cloud decision transports, and Research bootstrap/admission. Cloud routes remain unchanged. That checkpoint did not enable local Responses, calibrated typed decisions, or a local Research relay. Shared AI Providers' source indicates an authenticated OpenAI-style chat listener but does not establish the remaining protocol compatibility; no live provider was contacted. The focused suite reported 139 passed and one historical-contract test deselected; pre-change probes timed out, so the red phase was not observed. See the implementation plan's Task 2a for exact verification scope.

## Remaining backend contracts

Preserve API/MCP service ownership, immutable release and data identities,
request-key idempotency, durable admission, provider-specific billing and the
existing Modal adapter. Never default silently to cloud when local is selected.

| Contract owner                                                                     | Required deliverable                                                                                                                                            | Acceptance evidence                                                                                                                              |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `core/model_registry.py`, `core/llms.py`, Workshop and research adapters           | Capability-aware model routing and a provider gateway; reuse shared AI provider infrastructure over a supported wire protocol, not Python imports of TypeScript | Local chat, structured output, tools, Responses and typed-decision contracts; failure injection, explicit fallback and model provenance          |
| `services/training_preparation.py`, `training_transfer.py`, `finetuning_runner.py` | Local preparation, data materialization and durable submit/poll/cancel using existing runner interface; pin backend and artifacts per job                       | Same contract tests for Modal and local runner, with real CUDA PEFT training on a supported cached model                                         |
| `services/finetuning_checkpoints.py`, deployment archive/restore                   | Backend-scoped immutable artifact manifest, atomic publish, validated weights, authorized download and restore                                                  | Interrupted writes never count as complete; hashes, tenant isolation and restore test                                                            |
| Durable job admission and GPU worker                                               | One exclusive GPU lease per device initially; lease fencing, restart reconciliation, cancellation and telemetry                                                 | Concurrent jobs cannot overcommit; crash and cancellation tests; no stranded process, lease or VRAM allocation                                   |
| `services/deployment.py`, `model_activation.py`, `inference_client.py`             | Local serving adapter with supported adapter/full-model capabilities; quality-gated, atomic activation and rollback                                             | Old active model remains on failure; new candidate must pass held-out evaluation and actual inference before promotion                           |
| `settings.py`, Compose, REST, MCP, Console and SDK                                 | Conditional required configuration by selected backend; native workspace, local Temporal and Docker research where supported                                    | Clean start with no cloud credentials, complete trace-to-training-to-serving journey, real Console and CLI/MCP conformance, existing cloud suite |

Training lifecycle model: queued → admitted → preparing → submitted → running →
completed / failed / cancelled. A lost acknowledgement becomes an unknown
submission outcome, reconciled from durable identity without duplicate launch.
Only a verified immutable artifact permits deployment; only a passing evaluation
and serving readiness permit activation. A failed activation retains the prior
alias. Terminal transitions release the lease and are idempotent. These are
required invariants, not yet verified local-backend behavior.

The available RTX 5070 Ti reports 16,303 MiB total. Quantization, sequence
length, adapter rank, optimizer and model family determine fit; no blanket
support claim is valid without measured peak memory and real training. A local
model may lack tool, structured output, Responses or typed-decision support;
report unsupported capabilities rather than substituting remote calls.

### Workshop Responses opt-in

List the exact compatible unprefixed model ID in both `OVERMIND_LOCAL_LLM_MODELS` and `OVERMIND_LOCAL_RESPONSES_MODELS`, then select its `local/` ID in `WORKSHOP_AGENT_MODEL`. The configured endpoint must implement Workshop Responses streaming, tools, and the request options it receives. The exact returned wire model must match the requested model; local task history stays on the pinned local model across turns. A loopback fixture using the existing Responses SDK verified this transport and failure isolation, not compatibility with any real model. The expanded regression suite passed 188 tests (one disposable-database teardown warning). Typed decisions and Research relay are not enabled. See Task 2b in the implementation plan for commands and evidence.

### Native choice-decision transport

The internal `decide` service accepts an explicitly configured local System One model using the independent decision endpoint and model allowlist. It validates native probabilities and exact identity over HTTP, does not reuse cached local results, and does not send local requests through the cloud transport. The isolated fixture and cloud regressions passed 49 tests. This is not a real-model calibration or inference result. The public gateway, local judge/evaluation policy selection, capacity scheduling, and Research relay remain open. See Task 2c in the implementation plan.

### Local judge and evaluation selection

Set `OVERMIND_LOCAL_DEFAULT_DECISION_MODEL` to an explicitly allowlisted native model. New evaluation runs and suites retain that model ID; local capability classification and scoring use the native decision service without generative fallback or cloud explanations. Successful local metrics retain provider probabilities, confidence, model identity and usage. The public gateway, Research relay, real-engine validation, immutable release pinning and capacity scheduling remain open. See Task 2d for the 68-test regression run, 16-test focused recheck and 20-test cloud classification run.

### Public System One gateway

An authenticated project-scoped request to `/api/v1/systemone` may explicitly select a decision-allowlisted `local/<id>`. The existing native transport returns validated choice, noul and score responses with exact model identity and reported usage, without cloud fallback or cloud charges. The chat model list and training catalogue are unchanged. The loopback and cloud regression run passed 76 tests (one optional torch skip); the final gateway checks passed 12 tests. See Task 2e for exact commands. Research relay and real-provider qualification remain open.

### Local Research relay

New Research agents can select an explicitly allowlisted native chat model using `OVERMIND_LOCAL_RESEARCH_MODELS` and `OVERMIND_LOCAL_RESEARCH_MODEL`. Their saved model and signed session model key prevent retargeting the relay to cloud inference. The existing admission journal, leases and call limits remain authoritative. The local OpenAI SDK path checks wire model identity and stream completion, preserves reported usage, and does not dispatch cloud billing. Loopback fixtures prove the backend relay contract, not the full OpenHands runner or actual model compatibility. Endpoint/release pinning, local capacity scheduling, other Research cloud dependencies and credential-free platform startup remain open. See Task 2f.

### Immutable local checkpoint storage

The internal `LocalArtifactStore(root)` publishes bytes under a project/job UUID identity, verifies size and SHA-256, and opens the verified descriptor for restoration. Publication uses a private staging directory and a same-filesystem atomic rename. Twelve focused tests cover replay, competing writers, interrupted writes, malformed manifests, corruption, symlinks and project namespace separation. The store is not yet connected to training jobs or public downloads. It assumes a trusted POSIX root and trusted writers; ZIP and model-weight validity, pinned recipe identity, external authorization and actual local preparation remain separate gates. No production root has been selected.

### Job-bound local checkpoint downloads

`publish_local_checkpoint` records an immutable local archive intent tied to the project/job, requested recipe fingerprint and expected SHA-256 before writing. A verified size marks publication complete; matching retries recover interrupted publication, while conflicting recipes or digests fail closed. The existing deployed-model checkpoint listing issues a signed URL for a completed local archive. The download rechecks the issuing user's active project membership and API-key restrictions, validates the database receipt against disk, and streams the same verified descriptor. Links expire after one hour and are bearer capabilities; production must use a strong signing secret, HTTPS and redacted query-string access logs. This uses the existing listing response and CLI/MCP download guidance, with no SDK or generated client contract changes. Jobs without explicit local archive intent retain the existing S3 path, including Modal retention. Training runner activation, ZIP/weight qualification, local preprocessing and storage deployment remain open.

### Offline CPU preparation

`prepare_local` is an internal, explicit chat/SFT preparation entry point. It reads exact project-scoped train and optional validation cells, checks their training contracts and fingerprints, and exports the same row format as the Modal preparation service. Set `OVERMIND_LOCAL_PREPARATION_PYTHON` to an absolute executable path in a separately provisioned CPU tokenizer environment and `OVERMIND_LOCAL_ARTIFACT_ROOT` to persistent operator-owned storage. Supply a trusted, complete local fast tokenizer snapshot directory (not a Hub ID). No package installation, model download, remote tokenizer code or GPU training is requested by this adapter. The CPU process invokes the existing upstream `preprocess.run` and `pretok_row` with offline Hugging Face settings and no inherited provider credentials.

The preparation identity binds the cells, model, context, objective, tokenizer file hashes, processor/data-format/training code, adapter and worker source hashes, and installed runtime versions. A private staged output is atomically renamed into a project-scoped preparation directory. A replay verifies the receipt and file checksums; incompatible reports never publish usable token shards. The configured filesystem, executable, packages and tokenizer snapshot are trusted operator inputs; offline flags are not an OS network sandbox, installed version strings do not attest package bytes, and a tokenizer directory is not proof that it belongs to the declared model release. Real model tokenizer qualification, native decision encoders, durable job scheduling, artifact power-loss durability and local training dispatch remain open. This internal path does not create or advance a Modal preparation or activate a training backend.

### Exact local training selection

`materialize_local(project_id, job_id, preparation)` accepts a retained, verified local preparation receipt for a project-scoped job awaiting launch without a remote ID. The current job and frozen dataset versions must match its saved recipe and preparation configuration. The shared training export and validation code performs the existing disabled, separate-dataset or grouped validation split, then the existing row-key materializer writes the exact selected tokens in order, including duplicates. A private project/job directory retains the row keys, token files, split metadata, recipe fingerprint, preparation receipt digest and file hashes; matching retries verify that receipt instead of selecting again. Modal uses the same exporter as before. No worker is queued, no job status is advanced and no new REST/MCP action is exposed.

The first selection uses the current existing dataset split policy. Selection storage assumes a trusted operator-owned filesystem and caller; the receipt is not an independently trusted signature or an execution authorization. Durable scheduler admission, independently pinned selection receipt, real tokenizer/model qualification and checkpoint reload remain open.

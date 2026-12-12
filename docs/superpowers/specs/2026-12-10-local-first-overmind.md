# Local-first Overmind specification

## Problem and outcome

Self-hosting currently requires OpenRouter, Modal, AWS and Hugging Face credentials. Make all supported workflows executable with local compute, locally held model weights and local durable storage, without changing the contracts of cloud deployments. Baseline revision ef2abdb0 and observed evidence are in [local-first-migration](../../local-first-migration.md). Explicit local chat transport and REST gateway are already implemented on the feature branch; they do not constitute an offline deployment.

## User stories

1. As an operator, I want to boot without cloud credentials, so that my deployment can remain offline after provisioning.
1. As an operator, I want to select local or cloud backends explicitly, so that data never leaves my machine accidentally.
1. As an operator, I want to reuse shared provider configuration through a supported wire protocol, so that model selection has one owner.
1. As an evaluator, I want local structured generation and judging with exact model identity, so that I can trust reproducible scores.
1. As an evaluator, I want unsupported decision protocols reported distinctly, so that a chat model cannot masquerade as a calibrated classifier.
1. As an agent, I want Workshop and Research to run with local sandboxes and compatible model protocols, so that trace data remains private.
1. As a trainer, I want pinned data and model revisions and verified CUDA PEFT, so that training is reproducible.
1. As a trainer, I want queueing and cancellation, so that competing jobs cannot exhaust VRAM or strand resources.
1. As an operator, I want restart reconciliation of uncertain submissions, so that retrying does not duplicate training.
1. As a trainer, I want checkpoint integrity checks and authorized restore/download, so that corrupted or cross-tenant artifacts cannot be used.
1. As an evaluator, I want held-out comparison with the incumbent, so that promotion requires evidence.
1. As a deployer, I want atomic activation and rollback, so that a failed candidate cannot replace a working model.
1. As an API, CLI, MCP or Console user, I want the same durable status and errors, so that switching interfaces changes nothing.
1. As an existing cloud operator, I want old configuration and jobs to retain their provider and behavior, so that upgrading is safe.

## Decisions and contracts

Use existing Django services, PostgreSQL admission, Celery and Temporal; no second scheduler. Use existing BaseFinetuningRunner interface; extend preparation, transfer and deployment separately rather than pretending Modal-specific operations are generic. Reuse the upstream Unsloth/PEFT data and training code where it runs on the target GPU. Shared AI Providers is currently a TypeScript library with a Workbench API; reuse it through a verified OpenAI-compatible service, not through copying internal TS files or assuming a gateway exists. Initially allow an operator-supplied endpoint (LM Studio/Ollama). A local default is opt-in via OVERMIND_LOCAL_DEFAULT_MODEL, exact unprefixed ID from OVERMIND_LOCAL_LLM_MODELS. It selects chat-completions tasks (default, judging, criteria, recommendation, explanation, assistant, training review), never the Research runtime relay, Workshop Responses or System One. An unset value preserves existing chains; invalid configuration fails closed. Explicit cloud calls retain their existing route in hybrid deployments. Local models have unknown context until independently verified; no OpenRouter catalog call for local context. Local-only profile later rejects explicit cloud routes and enables only implemented capabilities. No fake credentials. Secrets remain environment references.

Workshop may separately opt into a compatible Responses model through `WORKSHOP_AGENT_MODEL=local/<model-id>` and the `OVERMIND_LOCAL_RESPONSES_MODELS` subset of the existing local model allowlist. Its original local model identity is retained across turns; the unprefixed wire identity must match the completed response exactly. Requests use the existing Responses SDK with no redirect, ambient proxy or cloud fallback. The endpoint is operator-configured and must remain stable while a task runs. This transport contract does not imply support for typed decisions, Research relay, or any particular model/runtime.

Native choice decisions use an independent, explicitly allowlisted System One endpoint (`OVERMIND_LOCAL_DECISION_URL`, `OVERMIND_LOCAL_DECISION_MODELS`, optional `OVERMIND_LOCAL_DECISION_API_KEY`). The internal service retains native probability and confidence validation, exact model identity, and unknown usage. Local calls do not fall back to chat or cloud and are not cached until a stable provider/release identity is established. An explicit `OVERMIND_LOCAL_DEFAULT_DECISION_MODEL` selects native capability classification and scoring; new evaluation runs and suites pin the decision ID. Local uncertainty does not trigger generative fallback, and local score explanations do not send evidence to another model. Successful local metric records retain probabilities, confidence, identity and usage. The existing authenticated System One gateway accepts explicitly allowlisted local model IDs, validates choice, noul and score answers, enforces project scope, and does not dispatch cloud inference or charge cloud credits. Existing cloud selection and billing remain unchanged; model discovery remains separate.

Research relay selection is independent of the default chat model: `OVERMIND_LOCAL_RESEARCH_MODELS` declares compatible local chat/tool-streaming model IDs and `OVERMIND_LOCAL_RESEARCH_MODEL` selects the exact unprefixed ID for new agents. The durable agent model and signed session model token bind local calls to the same model. The existing lease, authority, call limit and journal govern admission; local usage is recorded without cloud billing. Responses must match the exact wire model and complete the stream; partial output does not constitute a successful call. The runner uses the existing chat relay rather than receiving the provider secret. Endpoint/release pinning and actual runner qualification are separate; other Research tools may still use cloud services.

Store backend identity and immutable model/data/release fingerprints on durable records before dispatch. Define narrow backend operations for preparation, submission/poll/cancel (existing runner), artifact publish/read/verify, serving readiness/activate/stop; implementations own vendor details. Local artifacts initially use a persistent filesystem, opaque manifest with SHA-256 and atomic same-filesystem publish, tenant-scoped IDs and authenticated downloads; optional S3-compatible storage can follow without making another service required. Do not prune until verified publication. GPU execution uses one exclusive device lease, durable owner and monotonically fenced attempt identity; no stealing after expiry without verified worker death. No global model unload or process termination outside this platform's ownership. Prefer local serving engine matching verified weights and adapter format, not a mandatory second inference server.

```mermaid
stateDiagram-v2
  [*] --> queued
  queued --> admitted: device lease granted
  admitted --> preparing
  preparing --> submitted: durable intent
  submitted --> unknown: acknowledgement lost
  unknown --> running: reconcile same attempt
  unknown --> failed: proven no running attempt
  submitted --> running
  running --> verifying: training exits successfully
  verifying --> completed: immutable artifact verified
  running --> cancelled: worker stopped
  running --> failed: worker stopped
  preparing --> failed: preparation fails
  verifying --> failed: invalid artifact
  completed --> evaluating
  evaluating --> ready: held-out gate passes and serving verified
  evaluating --> rejected: gate fails or evidence missing
  ready --> active: atomic alias switch
  active --> ready: rollback to prior verified alias
```

Invariant: at most one owning GPU attempt per device; terminal training releases only its own lease after process exit; unknown submission never causes a duplicate launch; ready/active candidates require verified weights and pinned eval evidence; failed activation leaves previous alias unchanged. Preserve current job request-key and project scoping. Missing metrics stay unknown. Rollback must not delete artifacts. Use existing public API and MCP service seam; regenerate API clients only for schema changes.

## Checked lifecycle design

The reusable bounded TLA+ model is [LocalTrainingLifecycle.tla](models/LocalTrainingLifecycle.tla) with [configuration](models/LocalTrainingLifecycle.cfg). Run from the model directory with `java -cp "$TLA2TOOLS_JAR" tlc2.TLC -workers 1 -config LocalTrainingLifecycle.cfg LocalTrainingLifecycle.tla`. TLC 2.19 checked two competing jobs and one lease: 3,345 generated states, 704 distinct states, complete search depth 20, no invariant violations. Pstack statechart also verified NoDeadlock; its automatic chart was omitted because 704 exceeds its 500-state chart budget. The diagram above is the human-readable design. This bounded safety check assumes confirmed provider outcomes and does not prove live process fencing, eventual progress, GPU cleanup, or production refinement; Task 4 must test these against the implementation.

## Acceptance and test ownership

- Configuration: zero required cloud credentials for local boot, no outbound network beyond explicitly configured local services in an offline journey; default cloud startup still validates its required keys.
- Transport: exact local model identity, structured and streamed results, tools, explicit errors on unsupported protocols, no cloud fallback on outages/redirects; cloud billing and routing regressions green.
- Lifecycle: real Postgres concurrency, restart/cancel/lost acknowledgement, checksum failure, tenant isolation, stale fence; bounded model-checker explores interleavings and reports invariant violations with counterexamples.
- Actual local run: cached supported model, exact pinned dataset, successful CUDA adapter training/reload, held-out comparison, activation and real gateway inference; report peak allocated/reserved GPU memory, wall time, tokens/s, score and cleanup state. Repeat from recorded fixture and environment. No claim of CUDA from mere model output.
- Conformance: same journey via service/API/MCP, CLI SDK smoke and actual Console workflow; targeted cloud test contracts plus CI platform suite. Record command, fixture, configuration without secrets, revision and results. No fake provider proves actual hardware capability.

## Out of scope and limits

No blanket support for every catalog family, distributed training, full-parameter training on a 16 GiB GPU, new SaaS, automatic cloud signup, unrelated lint remediation or switching the production .env before conformance. Unsupported features must reject at admission with a precise capability reason. Provision model weights/toolchains explicitly; zero mandatory cloud credentials is not a claim of air-gapped installation. No automatic promotion from training loss alone. Existing cloud backend stays optional, not removed.

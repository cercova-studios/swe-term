# swe-term Architecture

This is the authoritative architecture contract for the repository. It describes
both the implemented system and the accepted target design; every contract is
marked accordingly so plans are not mistaken for shipped behavior.

Specs, plans and task lists live as artifacts on GitHub issues. Comparative
evidence, design history and detailed validation records live in the
[project wiki](https://github.com/cercova-studios/swe-term/wiki). Those records retain their dates, status and
limitations.

## 1. Document Contract

- Read this file before architectural work, feature design, or non-trivial code
  changes.
- `Implemented` means the contract is present in current source and can be cited
  as runtime behavior.
- `Target` means the contract is an accepted design constraint but is not yet a
  runtime claim.
- The status of a contract changes only when source, tests, and this document
  change together.
- `docs/core/ARCHITECTURE.md` is a compatibility pointer, not a second source of
  truth.

## 2. Design Goals

- A general-purpose, minimal agent harness that can extend and improve itself
  under the harness's authority (see the
  [agent-editable harness direction](https://github.com/cercova-studios/swe-term/issues/40)).
- One runtime behind three surfaces: the TUI, headless mode, and language SDKs
  (Python and TypeScript for Node/Bun) that embed the agent in another
  program, in the manner of the Claude Agent SDK and pi's
  `@earendil-works/pi-coding-agent`. obsidian-agent is the first SDK
  consumer and replaces LangGraph with it.
- Minimal, stable Go core with explicit interface boundaries.
- Single-binary, local-first operation with optional sidecars and services.
- ACP-aligned protocol model at the frontend/core boundary.
- Deterministic safety and clear operational behavior.
- Cloud-agnostic capability ports without vendor lock-in.
- Cheap operation in constrained environments: stream instead of buffer, keep
  resident state bounded, and load capabilities lazily.

## 3. Core Principles

- Keep the core small; push specialized logic to extensions.
- Treat architecture as contracts: interfaces over framework magic.
- Prefer immutable snapshots and explicit state transitions.
- Separate agent infrastructure from product surface concerns.
- Optimize for debuggability, replay, and predictable rollback.
- Spend complexity only on correctness or a measured operational constraint.
- The harness owns authority, state, and ground truth; the model owns
  cognition. Boundaries (approval, effect declarations, confinement, the
  control journal, receipts, provenance, budgets) are durable core contracts.
  Cognitive aids (planning scaffolds, prompt structure, reflection loops,
  per-model edit formats, summary-based compaction) are optional, configured
  per model, and expire when an ablation shows no lift. The core never imposes
  a fixed plan/act/reflect structure on the loop. The register is
  [`docs/core/MECHANISM_LEDGER.md`](docs/core/MECHANISM_LEDGER.md).

## 4. System Shape and Boundaries

### Layers

1. **Frontends** — TUI, headless/pipe mode, and SDK clients (target), all
   over the same protocol.
2. **Core (Go)** — provider event contracts today; target agent loop, state,
   approval, policy, journal, and verification control plane.
3. **Extensions** — providers, tools, analyzers, and sidecar adapters.
4. **External services (optional)** — retrieval, indexing, and sandboxes behind
   narrow adapters.

### Boundaries

- Frontend/core communication remains wire-protocol friendly.
- Core/extension interaction is interface-driven.
- Extension internals never leak into the core state model.
- Frontends render state; they do not own provider pricing, policy, verification,
  or persistence semantics.
- Heavy or language-specific engines run out of process behind bounded adapters.

### Current runtime slice

The TUI and one-shot CLI use the same stream contract. Ordinary chat sends
one request per turn. With [`--agent`](main.go), [the Go loop](agent/loop.go)
streams text and reports each tool request and outcome. A new call requires
a completed provider response, a unique call ID, a name in the catalog and
[validated arguments](agent/arguments.go). The local catalog accepts flat
objects with named string and integer fields, required keys and integer
minimums. Integer arguments must fit a signed 64-bit integer and use plain
decimal digits with an optional minus sign. The Go adapters reject decimal
points and exponents. The validator rejects extra or duplicate arguments and unsupported
schema keywords. The final model call must answer.

The [recovery fixture](agent/dispatch_crash_test.go) explicitly supplies
the dispatch journal. A pending call blocks replay of any other call.
Recovery requires a matching recorded intent and
reports the request and outcome without charging another model turn.
Ordinary chat history cannot authorize recovery. The disposable CLI session
does not offer resume.
Optional OTLP tracing wraps the inner provider once per model call.
With `--agent --trace PATH`, the CLI creates a new mode-0600 JSONL file before
opening the sandbox. [AgentLog](internal/telemetry/agent_log.go) observes
prompt events synchronously and persists only allowlisted labels, timing and
numeric usage. Write or close failures cause a nonzero exit. The file outlives
the session and carries no dispatch or recovery authority.

The OpenAI adapter uses structured messages and a response ID to continue
tool exchanges within a prompt. Follow-ups use conversation text and the
same disposable container. Live session resume remains a target. The crash
fixture supplies the saved assistant request and its own isolated workspace.

## 5. Domain Types

| Contract | Status | Role | Source or intended home |
|---|---|---|---|
| `Message`, `StreamRequest`, `StreamEvent`, `Model` | Implemented | Provider-neutral request and streaming event vocabulary | [`core/provider.go`](core/provider.go) |
| `Provider` | Implemented | Streams completions and exposes model capabilities | [`core/provider.go`](core/provider.go) |
| `Usage`, `UsageTotals`, `Response` | Implemented | Provider-reported completion and session accounting. `Usage.InputTokens` is **uncached** input; `gen_ai.usage.input_tokens` is defined cache-inclusive, so exporters must reconstruct the total rather than copy the field | [`core/usage.go`](core/usage.go) |
| Bounded tool loop | Implemented (opt-in agent) | Validates requests against the session catalog, dispatches serially and returns typed outcomes | [`agent/loop.go`](agent/loop.go) |
| `Tool` | Implemented | Declares a versioned schema and executes a bounded invocation | [`core/tool.go`](core/tool.go) |
| `EffectDeclaration` | Implemented | Per-invocation paths, processes, network destinations, and secret names, with an observation level | [`core/effect.go`](core/effect.go) |
| `SessionStore` | Target | Persists sessions, journal checkpoints, task snapshots, and receipt indexes | [`core/`](core/) |
| `TaskSnapshot` | Target | Externalized, typed task state updated only from attributable evidence | [`core/`](core/) |
| `ControlEvent` / `ControlJournal` | Implemented | Durable ordered lifecycle record used by the safety monitor; JSONL file journal assigns sequence and fails loudly on corrupt or gapped records | [`core/journal.go`](core/journal.go), [`core/control_monitor.go`](core/control_monitor.go) |
| `VerificationReceipt` | Target | Fresh, source-bound evidence that an obligation was discharged | [`core/`](core/) |
| `Obligation` | Target | Required check with kind, risk policy, status, and minimum V&V rung | [`core/`](core/) |
| `MutationLease` | Target | Enforces a single active mutation owner | [`core/`](core/) |
| `ContextPacket` / `Provenance` | Target | Pre-model context item with source, snapshot version, freshness, three-valued scope completeness, and resolution tier | [`core/`](core/) |

Target type names describe contracts, not frozen Go identifiers. A feature plan
may refine their representation without weakening Sections 6 or 10.

## 6. Control and Safety Model

- Risky or mutating actions pass through policy-gated approval.
- Read-only scheduling and safety authorization are separate decisions.
- A tool invocation declares bounded effects before execution. Observed effects
  outside that declaration fail closed and produce an auditable mismatch event.
- Approval, mutation lease, observed effect, snapshot, and verification events
  are written to a durable ordered control journal. Lossy telemetry is separate.
- A small deterministic monitor enforces ordering and closed, hand-authored rule
  IDs. The model may explain rules; it cannot create or weaken them.
- Tool truncation, timeout, cancellation, denial, and execution failure are
  distinct states. Omitted output has a durable artifact handle.
- Sandbox and escalation are adapters; missing required confinement is an error.
- Secret names may enter declarations and receipts. Secret values never do.

## 7. State and Context

- Prefer immutable snapshots and typed transitions over mutable global state.
- A token threshold decides when to compact, not what survives compaction.
- Compaction preserves a protected spine: active constraints and approvals,
  unresolved errors, disproven hypotheses, dirty-file state, obligations, and
  artifact handles.
- Every injected context item carries its source, snapshot/version, and
  freshness. Staleness is checked rather than assumed away.
- A verification receipt binds source state to verifier identity: binary digest,
  arguments, rule/config digest, sandbox/runtime, and relevant lockfiles.
- Graph reachability is three-valued: `found`,
  `not_found_in_complete_scope`, or `unknown`.
- Recoverability requires persisted sessions, resume semantics, and replayable
  control events.
- Multiple bounded read-only investigations may run concurrently under a shared
  budget, but they join before mutation.

## 8. Portability and Deployment

- Provider/model, storage, sandbox/compute, and retrieval/indexing are capability
  ports with swappable backends.
- The reference deployment is a local modular monolith and single Go binary.
- Sidecars are optional, independently restartable processes with versioned,
  bounded protocols.
- **Implemented (standalone; not yet called by the harness):**
  [`extensions/distiller`](extensions/distiller/README.md) is a Rust CLI and
  library that converts URLs, HTML and born-digital PDFs to Markdown,
  `article-extraction/v1` JSON, EPUB and KFX. Install with
  `cargo install --path extensions/distiller --locked`; the binary is
  `distiller`. Its Go tool adapter remains a target (Section 9).
  Boundary facts this contract owns: `--stdin` extraction never fetches a
  source or calls a model; EPUB publication never overwrites an existing
  file; EPUB covers (Muse) and PDF reconstruction (OpenRouter) make paid
  external model calls with `MODEL_API_KEY` injected at runtime; a cover costs
  one request per cache miss with no automatic paid retry, and cache
  reservations keep ambiguous billing visible after an interruption;
  rendering is left to the consumer. Pipeline stages, validation gates and limits are in
  [`extensions/distiller/ARCHITECTURE.md`](extensions/distiller/ARCHITECTURE.md).
- Moving to services requires a measured isolation, scaling, or ownership pain;
  it is not the default evolution path.
- State formats and journal schemas outlive implementations and require explicit
  versioning and migration paths.

## 9. Extension Points

- **Provider adapters — implemented.** Add model backends without changing core
  stream semantics.
- **Observability decorators — implemented.** Wrap any `core.Provider` to emit
  telemetry without changing stream semantics.
  For per-prompt diagnostics, `agent.Agent.BeginPrompt` creates an observer
  before streaming. Observers must leave requests and events unchanged.
  [`internal/telemetry`](internal/telemetry) is the first such decorator: it
  traces each `Stream` call with OpenTelemetry `gen_ai.*` attributes and is a
  strict pass-through, forwarding every `StreamEvent` unchanged, in order, and
  exactly once. A decorator here may observe but never repair, reorder,
  filter, or synthesise an event, because doing so would mask a Section 10
  invariant violation rather than report it; enforced by
  `internal/telemetry/provider_test.go`. No OpenTelemetry type enters
  `core` (invariant 13). Tracing is off unless an OTLP endpoint is
  configured, so a default local run opens no connection. Design evidence:
  [Instrument swe-term with GenAI tracing conventions (#43)](https://github.com/cercova-studios/swe-term/issues/43).
- **Tool adapters — local sandbox implemented.** [The session](internal/sandbox/shell.go)
  accepts a host-selected [backend](internal/sandbox/backend.go). Agent mode
  approves only the offline shell and reads of its own [output artifacts](internal/sandbox/output.go).
  The session checks the backend's isolation profile before opening it,
  binds approval to its declared process and checks the observed process
  at launch. It owns deadlines, output limits, journal and reset policy.
  [Main](main.go) selects [Podman](internal/sandbox/podman.go), the first
  backend. It owns image checks, process isolation and container cleanup.
  The guest receives no checkout mount or provider key. A new backend must
  pass the [offline session tests](internal/sandbox/shell_test.go).
  Exit removes the private session journal. Add bounded actions with the same manifest, effect,
  journal, and receipt contracts in every implementation language
  ([`core/tool.go`](core/tool.go),
  [`core/effect.go`](core/effect.go),
  [`core/journal.go`](core/journal.go)). The
  future tool manifest declares a replay policy. The local dispatcher already
  enforces the journaled replay rules for the harness-owned fixture. The host
  assigns one private session journal per isolated workspace and supplies the
  persisted request when resuming. A version 2 `tool_effect_mismatch`
  records the unexpected effect, invalidates the current receipt and
  settles the call as failed in one event. A rewritten result stores only
  a rewrite flag for the arguments. Redelivery reconstructs them from
  the matching, fingerprinted request. Approval, confinement, effect observation
  and output sanitization are trusted adapter responsibilities.
- **Analyzer/enrichment adapters — target.** Add pre-model context with explicit
  source, version, scope completeness, and freshness. The Fleet CPG engine is
  the first such adapter (target; not yet implemented): a code property graph
  engine producing a materialized context packet per PR, out-of-process
  behind `internal/analyzer/cpg`. Evidence for its design is preregistered
  `benchmark` experiments, each with its evidence and reproduction steps on its
  [`[Experiment] fleet-cpg-*` issue](https://github.com/cercova-studios/swe-term/issues?q=label%3Aexperiment+fleet-cpg);
  the implementation plan is
  [Fleet CPG engine implementation (#41)](https://github.com/cercova-studios/swe-term/issues/41).
  An adapter of this kind must refuse to merge a diff overlay against a base
  snapshot whose revision is not the diff's parent revision, and report
  staleness explicitly instead of merging — a base one unrelated commit away
  from the true parent was measured to silently corrupt facts for files the
  diff never touched.
- **Session stores — target.** Swap persistence without changing state-machine
  semantics.
- **Policy and lifecycle hooks — target.** Intercept declared phases without
  rewriting the loop; hooks cannot bypass deterministic invariants.
- **Frontend protocol — target beyond the TUI.** TUI, headless, and ACP clients
  consume the same versioned event/state model.
- **SDK clients — target.** Thin Python and TypeScript libraries that start the
  `st` binary and speak the frontend protocol; they hold no loop, policy, or
  persistence of their own. A client may register tools implemented in its
  own language: the core calls them back over the protocol and applies the
  same effect, approval, journal, and receipt contracts as any tool adapter;
  it never loads client code in process. A client may supply a JSON Schema for
  the session result; the core validates it, providers declare support, and a
  violation is a failure. Submissions carry a caller request ID, and a
  repeated ID returns the existing submission. Go programs import `core`.
  The [agent kernel](agent/) imports only `core` and the Go standard library.
  It owns loop execution, approval callbacks, dispatch and recovery.
  [Tool event validation](core/tool_event.go) stays with the journal reducer
  so replay works without loading the kernel.
  The client-over-protocol shape keeps one implementation of the core across
  languages. obsidian-agent's requests OA-001 to OA-003
  ([ledger](docs/cross-project/obsidian-agent.md)) are its first contract.

Capabilities have two lanes: runtime/ad-hoc for iteration and compiled for
durable first-class support. Both emit the same versioned manifest and
policy-relevant events. Discovery is lazy and task-scoped; selected schema
versions are frozen into the session snapshot.

A capability moves into core only when independent extensions must agree on it
for safety, replay, or correctness. Popularity alone is not sufficient.

## 10. Invariants

These are non-negotiable and require mechanical enforcement or tests:

1. Exactly one terminal completion exists for a successful provider stream.
2. Approval precedes every mutating action that requires approval.
3. At most one mutation lease is active for a workspace.
4. Observed effects remain within the approved declaration.
5. Read-only investigations join and refresh contested state before mutation.
6. A lifecycle claim such as `verified`, `done`, or `ready_to_merge` requires a
   current receipt bound to the current source and verifier state.
7. Obligation kind and risk determine a minimum V&V rung; a model may escalate
   but never downgrade it.
8. Control events required for replay and safety do not drop.
9. Truncation, timeout, cancellation, denial, and failure are never flattened
   into successful text output.
10. Compaction cannot silently evict the protected spine.
11. Incomplete graph absence is `unknown`, not proof of non-existence.
12. Unknown pricing, provenance, freshness, or confinement remains explicit; it
    is never converted to a reassuring zero or success.
13. Extension internals and vendor-specific types do not enter core state.
14. Secret values are absent from prompts, journals, receipts, and artifacts.

## 11. Verification and Operations

- Table-driven trace tests cover fail-closed ordering and journal monitor rules.
- User-journey tests use mock providers and real local tool wiring; they assert
  observable behavior rather than implementation helpers.
- Receipt verification is independent of the model that requested the check.
- Evaluations separate tool invocation, task outcome, side effects, evidence
  quality, and reproducibility. Aggregate scores do not replace component data.
- Harness research follows the VCS-neutral specification, preregistration,
  isolation, and evidence-promotion contract in
  [`experiments/README.md`](experiments/README.md). Experiment infrastructure is
  tooling around the core, not a second agent loop or state model.
- Two experiment kinds share that contract: `mechanism-hypothesis` (paper-backed
  causal A/B claims about harness mechanisms) and `benchmark` (descriptive
  measurement of an external tool or artifact, gated by a design-document
  reference instead of a paper). A `benchmark` experiment is how a `Target`
  extension point in Section 9 — e.g. an analyzer/enrichment adapter — earns
  evidence before it has code. The Fleet CPG engine's nine curated bundles,
  on their [`[Experiment] fleet-cpg-*` issues](https://github.com/cercova-studios/swe-term/issues?q=label%3Aexperiment), are the
  first `benchmark` evidence recorded under this contract. Each bundle still
  says acceptance is pending; recording them here is not the human promotion
  decision in [`experiments/README.md`](experiments/README.md).
- Paper-backed hypotheses enter that contract through the mechanism-first
  discovery, source fallback, signal/noise triage, and selection workflow in
  the [`swe-term-paper-discovery`](.agents/skills/swe-term-paper-discovery/SKILL.md)
  skill. Discovery
  may propose an experiment; it cannot promote a claim into architecture.
- Architectural drift is sensed continuously by [`cmd/drift`](cmd/drift)
  against [`cmd/drift/baseline.json`](cmd/drift/baseline.json).
  It is a **ratchet, not a threshold**: it flags new or worsened values rather
  than enforcing an absolute target. `just ci` runs it in report mode;
  `just drift-strict` fails on any regression. Per-change gates live in
  [`internal/architecture/fitness_test.go`](internal/architecture/fitness_test.go).
  Re-baselining is a deliberate,
  justified act, never a way to clear a red signal. Every baseline move must
  name the change that caused it and why the new level is accepted; the record
  lives in the wiki's
  [research and experiments summary](https://github.com/cercova-studios/swe-term/wiki/Research-and-Experiments-Summary).
- During Go edits, `just go-complexity` uses ArchGraph to score named Go
  declarations on both sides of the current Jujutsu diff. The report is
  advisory and runs on demand. See [Go complexity feedback](CONTRIBUTING.md#go-complexity-feedback).
- Every harness mechanism has a row in
  [`docs/core/MECHANISM_LEDGER.md`](docs/core/MECHANISM_LEDGER.md). A cognitive
  aid needs a `mechanism-hypothesis` ablation before it ships by default and is
  re-ablated when a supported model changes; a boundary is measured for the
  friction it costs, not for whether it should exist.
- Operational failures must retain enough state to resume, explain the failed
  rule, and identify whether retry is safe.
- Rollback restores versioned session/harness records; it does not erase the
  audit trail.

## 12. In-Flight Refactors

These are accepted direction, not completed runtime claims:

1. **One-shot stream to agent loop.** Agent mode supports tool dispatch and
   interruption. In-flight steering remains a target.
2. **Tool safety contract.** Per-invocation declarations and the dispatcher
   cover the disposable shell and its output reader. Editing a host checkout
   requires its own confinement and approval contract.
3. **State expansion.** Define session snapshot, obligation ledger, mutation
   lease, receipt index, and durable control journal before production
   persistence.
4. **Frontend protocol seam.** Keep TUI behavior on core events while defining a
   versioned protocol usable by headless, ACP, and SDK clients, including
   client-hosted tool callbacks and schema-validated session results.
5. **Architecture path migration.** Root `ARCHITECTURE.md` is now authoritative;
   the old `docs/core/ARCHITECTURE.md` path remains a temporary compatibility
   pointer.
6. **Analyzer adapter: Fleet CPG engine (proposed, not accepted).** An
   out-of-process Rust sidecar (`cpgd`, sibling Cargo workspace `engine/`)
   behind `internal/analyzer/cpg`; slices defined in
   [Fleet CPG engine implementation (#41)](https://github.com/cercova-studios/swe-term/issues/41).
   The plan and the nine evidence bundles remain `acceptance pending`. This
   item is the direction under test, not a promoted architecture decision.

Plans that touch these items must state whether they advance, defer, or conflict
with the refactor. Conflicts require an explicit architecture decision.

## 13. Source Hierarchy

The root `ARCHITECTURE.md` owns architectural constraints and their
`Implemented` / `Target` status. Current source and tests decide whether a
constraint is implemented. If code contradicts an implemented claim here, stop
and resolve the drift before building on either version.

Scoped operating contracts govern their workflows unless they conflict with this file:

- [CONTRIBUTING.md](CONTRIBUTING.md) governs change delivery and documentation placement.
- [Mechanism ledger](docs/core/MECHANISM_LEDGER.md) governs mechanism classification and shipping rules.
- [Experiments](experiments/README.md) governs execution and evidence promotion.
- [Paper discovery](.agents/skills/swe-term-paper-discovery/SKILL.md) governs research selection.

Issues preserve roadmaps, plans and their status; the
[project wiki](https://github.com/cercova-studios/swe-term/wiki) preserves rationale, comparisons and historical
validation. Those records explain
decisions; a plan or dated result does not override current source or establish
current verification. Accepted targets remain explicit in this architecture contract.

## 14. How to Keep This Document Honest

Update this file in the same change when work alters:

- a layer or dependency direction;
- a domain contract in Section 5;
- an extension point or promotion boundary;
- an invariant, safety rule, or minimum verification requirement;
- a state, journal, receipt, persistence, or protocol schema;
- deployment shape, sidecar boundary, or source hierarchy;
- the status of an in-flight refactor.

For every update:

1. Label contracts `Implemented` or `Target` from current source evidence.
2. Link the owning source, test, plan, or evidence document.
3. Search for superseded names and paths across code, tests, prompts, and docs.
4. Remove stale compatibility surfaces unless their owner and removal condition
   are documented.
5. Run reference checks and the smallest relevant verification suite.

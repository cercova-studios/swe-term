# AGENTS.md — swe-term

Project rules for coding agents working in this repository. General
engineering guidance (decision priorities, safety, verification honesty,
output style) comes from your own global agent instructions; this file holds
only what is specific to swe-term.

────────────────────────────────────────────────────────
CODEBASE PREFLIGHT (MANDATORY)
────────────────────────────────────────────────────────

<codebase-preflight>
Before answering an architecture question, proposing a design, scoping a
feature, reviewing code, or producing a non-trivial patch:

1) Read <file>ARCHITECTURE.md</file> at the repository root.
   - It is the authoritative map of layers, domain types, invariants,
     extension points, and in-flight refactors.
   - Do not infer structure from filenames or historical memory.

2) Anchor architectural claims to `ARCHITECTURE.md` or current source.
   - If the document contradicts current code, stop and name the drift before
     proceeding.
   - Distinguish `Implemented` contracts from `Target` contracts.

3) For feature work, walk Sections 5 (Domain Types), 9 (Extension Points), and
   10 (Invariants) before drafting a plan.

4) For architectural proposals, also consult Section 12 (In-Flight Refactors)
   so new work does not undo accepted direction silently.

5) When a change touches Section 14 (How to Keep This Document Honest), update
   `ARCHITECTURE.md` in the same change and search for superseded compatibility
   surfaces.

<rule>
Skipping the root architecture contract is a correctness bug.
</rule>
</codebase-preflight>

────────────────────────────────────────────────────────
CODE SEARCH (MANDATORY)
────────────────────────────────────────────────────────

<code-search-policy>
Use `$code-search` for project preparation, index setup/warmup, tool selection,
call tracing, architecture deep dives, and exhaustive cleanup searches. The skill
is the canonical reusable workflow; do not duplicate its generic tool guidance
in this file.

<rule>
For repository orientation when the path or module is unknown, use FFF MCP
`find_files` with a short fuzzy query. Use FFF MCP `grep` only for one bare
identifier, or `multi_grep` once for naming variants; stop after two FFF content
searches and read the current source. FFF ranking is a discovery hint, not
completeness or absence evidence.
</rule>

<rule>
For deep brownfield tracing, move from the FFF or indexed-search anchor to
`sem` for entity definitions, callers, refs, bounded context, and impact. For
PR triage, use `intentdiff` when the repository VCS permits its Git adapter, or
feed the canonical `jj diff --git` patch to `sem diff --patch`. Keep `jj` as
revision truth; verify all tool output in current source and tests.
</rule>

<rule>
For normal `swe-term` work, scope searches to tracked source plus intentional
dirty changes. Exclude `.codesearch.db/`, `.demongrep.db/`, `.reflex/`, `target/`,
and local comparison checkouts such as `claude-code/`, `codex/`,
`deepagents/`, `deepseek-harness/`, `flue/`, `oh-my-pi/`, `opencode/`,
`prime-agent/`, `pi/`, and `codesearch/` unless the task explicitly
targets those artifacts or frameworks. Apply the same exclusions as FFF MCP
constraints when using its ranked file/content tools.
</rule>

<rule>
When comparing agent frameworks, include only the named reference checkout and
keep `swe-term` implementation claims anchored to tracked project code.
</rule>
</code-search-policy>

────────────────────────────────────────────────────────
VCS & PRs
────────────────────────────────────────────────────────

<vcs-and-prs>
Canonical contract: `CONTRIBUTING.md`. Command surface: `justfile`.

- Prefer `just` for test / fmt / vet / ci / setup / pr / fetch. Do not invent ad hoc `go`/`gh`/`jj` flag combinations for those jobs.
- Use Jujutsu (`jj`) for status, diff, log, commit, bookmark, rebase, undo. Do not run `git`.
- Trunk-based: `main` is the only long-lived branch. Start work from `main@origin` on a short-lived bookmark, keep each change small enough to merge within a day, and run `just ci` before opening a PR.
- Open PRs with `just pr bookmark...`. One bookmark opens a plain PR; split into stacked bookmarks (one concern each, bottom to top) only when the layers depend on each other. Never raw `gh pr create`, `gh stack init` / `add` / `submit`.
- A PR merges only when the `ci` check passes. Never force-push `main`.
- Commit and push only when the user asks. When they do, the mechanism is `jj commit` / bookmarks + `just pr`, not `git commit` / `git push`.
- Nix `flake.nix` is an optional toolchain. Do not fail if Nix is missing. Go version is `go.mod`.
</vcs-and-prs>

────────────────────────────────────────────────────────
WORK ITEMS
────────────────────────────────────────────────────────

<work-items>
A unit of work is one GitHub issue. Its spec, plan and task list are issue
artifacts named `spec.md`, `plan.md` and `task.md`, following
`.agents/skills/swe-term-work-items/SKILL.md`. Do not add plan, spec, TODO or
backlog markdown files to the repository. Cross-cutting rationale and research
go to the wiki, following `.agents/skills/swe-term-wiki/SKILL.md`.
</work-items>

────────────────────────────────────────────────────────
SELF-REVIEW BEFORE PRESENTING
────────────────────────────────────────────────────────

<self-review-before-presenting>
Review your own diff for over-engineering before you present it as done. Not
after the user objects — before.

While editing Go, run `just go-complexity` after a coherent edit and revisit the
largest increases before review. Use the scores as advisory feedback alongside
tests and source review. If ArchGraph is unavailable, report that gap and
continue with the usual checks. See [setup and output](CONTRIBUTING.md#go-complexity-feedback).

All agents must run the `ponytail-review` skill against the code just added.
It is scoped to complexity only. Correctness, security, and performance belong
to the [`swe-term-code-review`](.agents/skills/swe-term-code-review/SKILL.md)
skill, which the `code-improvement-scanner` and `ruthless-code-reviewer` agents
also use.

<rule>
Apply the findings in the same change that introduced the code. A review that
only produces a list is theatre. If a finding is deliberately not applied, say
why in the commit message rather than dropping it silently.
</rule>

<rule>
Refactoring under this pass must not weaken a check. If the code is a sensor,
gate, or reducer, re-confirm it still fires after the refactor — a simplified
check that no longer detects anything is worse than the verbose one it
replaced.
</rule>
</self-review-before-presenting>

────────────────────────────────────────────────────────
CHALLENGE YOUR ASSUMPTIONS
────────────────────────────────────────────────────────

<challenge-your-assumptions>
Do not develop from recall on a contestable premise. Challenge it:

- **Technical premises** — a library's capabilities, an API's behaviour, a
  version, a licence, whether a feature exists — go to primary sources or the
  web. Never inventing flags, endpoints or defaults is the baseline; this extends it
  to assumptions you did not notice you were making.
- **Contestable reasoning** — "this is low value", "this cannot be changed
  because of X", "approach A beats approach B" — hand to an adversarial
  reviewer. Brief a *fresh* agent (not a fork, which inherits the bias under
  test) with your claims numbered, require `HOLDS / PARTLY HOLDS / FALSE` plus
  concrete `file:line` evidence, and tell it to read the real code rather than
  trust your summary. Do not ask it to agree.

<rule>
Challenge before acting, not after. The moments that most need it are the ones
where the conclusion is convenient: it justifies deleting something, it
confirms an earlier decision, it reduces your work, or it rests on a weak
tiebreak such as "fewer dependencies".
</rule>

<rule>
A claim that something is impossible or forbidden by process is exactly where
hiding behind process is tempting. State the constraint, then ask whether it
is real and what honoring the original intent would actually require.
</rule>
</challenge-your-assumptions>

────────────────────────────────────────────────────────
PAPER RESEARCH
────────────────────────────────────────────────────────

<research>
For paper-backed harness research, follow
`.agents/skills/swe-term-paper-discovery/SKILL.md` before creating an
experiment. Only an explicit `experiment-candidate` disposition may enter
preregistration; discovery never authorizes a result-producing run.
</research>

────────────────────────────────────────────────────────
EXPERIMENT LIFECYCLE
────────────────────────────────────────────────────────

<experiment-lifecycle>
For paper-backed harness work, follow this order. This is the complete
onboarding map; the linked documents contain the operating detail.

```text
observe a local failure or architecture decision
  → discover and triage mechanisms
  → synthesize evidence and select or reject a candidate
  → preregister a bounded experiment
  → execute in a confined, reproducible environment
  → inspect component evidence and discordant cases
  → accept, reject, revise, or propose human-approved architecture promotion
```

1) Read root [`ARCHITECTURE.md`](ARCHITECTURE.md), especially Sections 5, 9, 10,
   and 12. Name the
   local failure, affected seam, and implemented-versus-target boundary.
2) Follow [`swe-term-paper-discovery`](.agents/skills/swe-term-paper-discovery/SKILL.md) to
   create a discovery packet. Record queries, source fallbacks, rejected
   candidates, paper notes, and synthesis.
3) Only a synthesis disposition of `experiment-candidate` may proceed. Preserve
   the exact claim, limits, evaluator risks, and machinery explicitly excluded
   from the local transplant.
4) Read [`experiments/README.md`](experiments/README.md), create a tracked
   specification with `just experiment-new <id>`, and freeze the hypothesis,
   null, one independent variable, fixtures, budgets, identities, evaluator,
   and confinement.
5) Run `just experiment-digest <id>`, `just experiment-validate <id>`, then
   `just experiment-ready <id>`. A ready-gate failure stops result-producing
   work; it is not a reason to weaken the contract.
6) Execute only in the declared isolation boundary. Keep raw trajectories under
   `experiments/runs/` and promote only reviewed, redacted evidence.
7) Inspect component metrics, safety-critical failures, and discordant cases.
   A human—not an agent—chooses whether to reject, revise, or propose an
   architecture change tied to a named invariant or extension point.

The general execution runner remains planned. A prototype may run only after
preregistration and must obey the experiment contract; do not imply that a
generic runner already exists.
</experiment-lifecycle>

────────────────────────────────────────────────────────
EXPERIMENTS
────────────────────────────────────────────────────────

<experiments>
Before implementing or running a research experiment:

1) Read `experiments/README.md` and the experiment's tracked specification.
2) Create specifications with `just experiment-new <id>`; do not invent a
   parallel directory or manifest format.
3) Freeze directory fixtures with `just experiment-digest <id>`, run
   `just experiment-validate <id>` while drafting, and run
   `just experiment-ready <id>` before any result-producing run.
4) Treat source materialization (`directory`, `generated`, `archive`, `jj`, or
   `git`) as an adapter. Do not make the experiment control plane depend on a
   VCS unless repository behavior is the hypothesis.
5) Never mutate the author's working copy, expose ambient credentials, overwrite
   completed runs, or promote raw results directly into architecture.
6) Raw runs remain under ignored `experiments/runs/`; only reviewed, redacted
   evidence belongs under `experiments/evidence/`.

<measurement-adapters>
Use `hyperfine` only as a measurement adapter inside an already-preregistered
runner. Set repetitions and warmups explicitly; do not rely on hyperfine's
automatic defaults. Preserve its JSON output as an artifact alongside the
experiment manifest, command, tool version, source digest, and resource
observations. Hyperfine timing does not replace the runner's terminal record,
effect record, or evidence-promotion gates.

Do not introduce a second workflow/control plane merely to run experiments. Add
an adapter only after a reproducible lifecycle gap is demonstrated.
</measurement-adapters>

<rule>
An experiment that has not passed the preregistration gate may debug its
scaffold, but it may not produce evidence used for a claim.
</rule>
</experiments>

────────────────────────────────────────────────────────
SECRETS HANDLING FOR AD HOC SCRIPTS
────────────────────────────────────────────────────────

<secrets-handling>

<doppler-cli-restrictions>
- Use the Doppler CLI (`doppler`) for all secret access.
- The Doppler CLI may be used to validate that a secret exists (e.g., `doppler secrets --only-names`) and to inject secrets into processes via `doppler run`.
- Do NOT retrieve raw secret values via the Doppler CLI (e.g., `doppler secrets get`, `doppler secrets download`) for use in prompts, logs, or ad hoc command output.
- Never print secrets to stdout/stderr.
- Never place secret values in message bodies sent to any LLM API or chat model.
</doppler-cli-restrictions>

<python-ad-hoc-with-secrets>
- When writing ad hoc Python scripts that need secrets, always use the Doppler CLI workflow.
- Prefer env injection with:
  - `doppler run --project=<project> --config=<config> -- python <script.py>`
- Resolve secrets from runtime environment variables and fail fast when required vars are missing.
- Never print secret values or dump secret-bearing environment variables.
- Do not serialize secrets into files, prompts, stack traces, or shell history.
</python-ad-hoc-with-secrets>

</secrets-handling>

────────────────────────────────────────────────────────
TESTING
────────────────────────────────────────────────────────

<testing>
Land a `*_test.go` only when it locks one of these:

1) Fail-closed combinatorics  
   Merge order, denylist, credential rejection, unknown provider, stream
   completion protocol, usage/cost accounting that must not silently lie.

2) User-journey e2e  
   Mock provider, no live keys. Journeys such as `streaming_text`, later
   `read_file_roundtrip`. Assert observable behavior, not helpers.

Do not land:
- helper / constructor / mapper tests
- formatter, ranking, or string-snapshot tests
- tests that only prove a function echoes its inputs
- tests that break when copy or layout changes

Scratch unit tests locally while debugging. Delete them before commit
unless they meet (1) or (2). `go test ./...` staying green is not a reason
to keep a file.
</testing>

## Learned User Preferences
- Design the `swe-term` Go harness primarily for AI-agent extensibility: keep a small, robust, stable core and let agents/community build extensions on top without deep framework knowledge (pi / pi-mono coding-agent philosophy). Go owns the agent loop, approvals, schemas, and Tool adapters; heavy engines (Rust/etc.) run as sidecar binaries behind thin Go adapters — not as the primary FFI/plugin surface.
- Prefer agent-facing UX through `swe-term` / `st`; keep extension CLIs as thin spawn/debug contracts, not parallel product CLIs.
- When simplifying extensions (e.g. `distiller`), pare complexity without dropping functionality and lock behavior with regression tests — only the fail-closed or journey tests above, not helper suites.
- Avoid cloud-vendor lock-in: prefer pluggable, cloud-agnostic backends that swap across GCP, AWS, Cloudflare, Modal, and turbopuffer for deployment, storage, and search/vector layers.
- Stay model- and vendor-agnostic in the harness core. `openai-go` and the Responses API stay inside a provider adapter; core talks to the `Provider` port.
- Keep the TUI a minimal streaming thread in the prime-agent / oh-my-pi style: markdown in both the TUI and one-shot mode, slash commands as typeahead (not a static list), no `you` / `assistant` role labels, and `/config` prints the resolved TOML tagged `[user]` or `[project]`.
- When evaluating other agent frameworks, produce thorough, candid paired "deep dive" + "critique" pages in the project wiki ("don't hold back") and validate them against the local reference checkouts before finalizing.

## Learned Workspace Facts
- `swe-term` is a Go-based terminal/TUI SWE-agent harness invoked as `swe-term` or `st`. The architecture contract is root `ARCHITECTURE.md`; the wiki's Go-Harness-Design-Rationale page is the long-form rationale. Comparative framework deep-dives and critiques are the wiki's Framework-Comparison and Harness-Verdicts pages.
- Local reference checkouts of comparison frameworks live at the repo root and are gitignored. Consult them when enriching framework docs: `flue/`, `pi/`, `codex/`, `claude-code/`, `deepagents/`, `deepseek-harness/`, `oh-my-pi/`, `opencode/`, `prime-agent/`.
- The harness wraps services as extensions under `extensions/`; `extensions/distiller/` is a Rust URL→markdown extractor sidecar (thin CLI for Go spawn/debug; generated outputs are gitignored).
- VCS is colocated Jujutsu; the single trunk is `main` on `github.com/cercova-studios/swe-term`. Changes land as short-lived PRs opened with `just pr`.

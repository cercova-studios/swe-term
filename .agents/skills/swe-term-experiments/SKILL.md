---
name: swe-term-experiments
description: Creates and preregisters swe-term harness experiments, keeps runs and evidence reproducible, publishes approved GitHub issue artifacts, and tears down run resources. Use for experiment planning, execution, evidence hygiene, or cleanup in swe-term.
---

<objective>
Run the requested phase of a swe-term experiment using the repository's
[experiment contract](../../../experiments/README.md). Keep the spec, raw run,
curated evidence, and promotion decision independently traceable.
</objective>

<quick_start>
From the repository root, read [architecture](../../../ARCHITECTURE.md) §§5, 9,
10, and 12 and the experiment contract. Identify the experiment ID and requested
phase. Use `just experiment-list` to find existing specs and resume from their
actual state. A planning request stops at the requested planning deliverable.
</quick_start>

<preregister>
1. Name the local failure or architecture decision and what a result could
   change. For a paper-backed `mechanism-hypothesis`, follow the
   [paper discovery contract](../swe-term-paper-discovery/SKILL.md) and require
   an `experiment-candidate` disposition. For a descriptive `benchmark`, cite the
   design document and the claim being measured.
2. For a new ID, run `just experiment-new <id>`. It creates
   `experiments/specs/<id>/manifest.json` and `fixtures/README.md`. Record the
   hypothesis, null, one independent variable, fixtures, commands, repetitions,
   randomness, tool and model identities, resource bounds, and evaluator with
   its acceptance rule in the manifest. Keep comparators and budgets fixed
   across paired variants.
3. Create or reuse the experiment's issue (step 2 of `<publish>` gives the title,
   label and type). Draft its `spec.md` artifact from
   [`templates/spec.md`](templates/spec.md) and attach it with
   `gh issue artifact create <issue> spec.md`. Follow
   [`swe-term-work-items`](../swe-term-work-items/SKILL.md) for editing and
   resolving artifacts. Preregistration freezes `spec.md`: after the ready gate,
   change it only through a new preregistration, never by editing the frozen
   version.
4. Freeze the source and evaluator identities. For directory fixtures, run
   `just experiment-digest <id>` and record the digest. Run
   `just experiment-validate <id>` while editing. Set the status to
   `preregistered`, then run `just experiment-ready <id>`. A failed gate blocks
   result-producing execution. Keep the frozen manifest and fixture bytes
   available for audit. Record any later design change as a separate
   preregistration before observing its results.
</preregister>

<run>
1. Use the experiment's declared runner and confinement. Each attempt gets a
   fresh local `experiments/runs/<id>/<run-id>/`. Materialize inputs outside the
   author's working copy, scrub ambient credentials, and enforce the manifest's
   network, resource, and environment bounds. Stop if the required confinement
   is unavailable.
2. Record owned paths and resource handles as you create them. Capture the
   resolved manifest, digests, tool/model identities, append-only events,
   observed effects, terminal outcome, and artifact index. A missing terminal
   record makes the run invalid. Preserve incomplete states and prior attempts
   with their own IDs.
</run>

<publish>
1. Review component metrics, failures, discordant cases, and provenance before
   selecting evidence. Keep raw trajectories local. Curate redacted evidence at
   `experiments/evidence/<id>/` (machine-read files) and the issue's
   `evidence.md` artifact (the write-up), under the
   [evidence contract](../../../experiments/evidence/README.md). Preserve
   negative and inconclusive outcomes. Report limitations and promotion status
   separately. Architecture promotion requires an explicit human decision.
2. With publication authorized, reuse the issue for this experiment ID, which
   preregistration created. For a
   new issue in `cercova-studios/swe-term`, use title `[Experiment] <id>`, label
   `experiment`, and issue type `Feature`. Use `gh issue create` with
   `--body-file`, `--label experiment`, and `--type Feature`. Record the pinned
   spec, result, limits, promotion status, and artifact checksum when available.
3. For `github.com` links in issue bodies and comments, use only repositories
   the project owner owns or attachments on that issue. Cite external GitHub
   sources as code-formatted repository names and commit SHAs or issue
   numbers. Avoid URLs, cross-repository mentions such as `owner/repo#123`,
   and other text GitHub would turn into a reference on an external repo.
4. Use `gh issue artifact` for reviewed evidence. For a ZIP, use the issue's
   web uploader, then register the attachment URL with
   `gh issue artifact create "$issue_url" "$attachment_url" --name "$artifact_name"`.
   Read back the artifact and verify that a download of the ZIP matches its
   recorded SHA-256. For public issues, verify the direct attachment signed out.
   Keep the manifest's repo-relative evidence path and retain machine-read
   fixtures and receipts. Remove duplicates only after verification and with
   authorization.
5. Add the finding, with citations, to the wiki's
   [research and experiments summary](https://github.com/cercova-studios/swe-term/wiki/Research-and-Experiments-Summary)
   through the [`swe-term-wiki`](../swe-term-wiki/SKILL.md) skill.
</publish>

<teardown>
1. On completion, failure, or interruption, stop only the run's recorded
   processes or services and release its other resources. Confirm ownership
   still matches before stopping a process or removing a resource.
2. Inspect the exact resolved paths before removing temporary execution state.
   Remove only entries the run created within its registered scratch or run
   directory. Skip symlink targets, ambiguous paths, pre-existing resources,
   other runs, the repository root, and home directories. Never clean with
   unreviewed globs or unresolved variables.
3. Keep the run record and diagnostic evidence. Record what cleanup succeeded,
   what remains, and the exact retained paths or handles. An interrupted or
   partial cleanup stays visible. Retrying cleanup must leave completed records
   and unrelated resources intact.
</teardown>

<success_criteria>
Report the latest verified gate, the run outcome and evidence location when
applicable, and any retained resources or cleanup failures. For publication,
give the issue and verified artifact links. A draft, an incomplete run, and a
proposed promotion each retain their status.
</success_criteria>

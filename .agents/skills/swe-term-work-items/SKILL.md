---
name: swe-term-work-items
description: Tracks each swe-term unit of work as one GitHub issue whose spec, plan and task list are issue artifacts (spec.md, plan.md, task.md). Use when planning, specifying, resuming or closing out a feature, fix, refactor, experiment or migration, and before adding a plan, spec, TODO or backlog file to the repository.
---
<objective>
Keep the repository limited to code, current contracts and inputs that tooling
reads. A unit of work lives on one GitHub issue in `cercova-studios/swe-term`.
That issue's `spec.md`, `plan.md` and `task.md` artifacts hold the specification,
the implementation plan and the task list.
</objective>

<where_to_write>
| Content | Home |
|---|---|
| What one unit of work must do, how it will be built, and its remaining steps | Its issue's `spec.md`, `plan.md` and `task.md` |
| Rationale, research and comparisons that span several units of work | The wiki, through the [`swe-term-wiki`](../swe-term-wiki/SKILL.md) skill |
| Current behavior, architecture constraints, setup, tests, and inputs or receipts that tooling reads | The repository |

Do not add plan, spec, TODO, backlog or status markdown files to the
repository. When a unit of work changes a current contract, update the owning
repository document, such as [`ARCHITECTURE.md`](../../../ARCHITECTURE.md), in
the same pull request.
</where_to_write>

<artifacts>
| Name | `--type` | Content |
|---|---|---|
| `spec.md` | `generic` | The problem, the decision, acceptance criteria and what is out of scope |
| `plan.md` | `plan` | The approach, touched files and contracts, verification and risks |
| `task.md` | `generic` | A checklist of verifiable steps, kept current as work proceeds |

Other artifacts are allowed, for example a root-cause analysis or curated
evidence. Each artifact name must be unique on its issue.
</artifacts>

<start_work>
1. Search for an existing issue first, for example
   `gh issue list --search "<terms>" --state all`. Reuse it if it covers the same
   work.
2. Otherwise create one. Use a short outcome-focused title, an issue type
   (`Feature`, `Bug` or `Task`), and a body of one or two sentences that link the
   artifacts:
   `gh issue create --title "<title>" --type Task --body-file body.md`.
   Experiments follow the title and label rules in
   [`swe-term-experiments`](../swe-term-experiments/SKILL.md).
3. Draft each artifact in a scratch directory outside the repository, then
   attach it:
   `gh issue artifact create <issue> spec.md`,
   `gh issue artifact create <issue> plan.md --type plan`, and
   `gh issue artifact create <issue> task.md`.
4. Read the artifacts back with `gh issue artifact list <issue> --json number,name,type`.
   An empty list after a create means the preview is unavailable for this
   repository. In that case, stop and report it; don't fall back to repository
   files.
</start_work>

<during_work>
1. To resume, download the current artifacts:
   `gh issue artifact download <issue> --dir <scratch-dir>`.
   Artifacts are identified by number, not by name. Resolve the numbers from
   `list` each time; don't assume that `spec.md` is number 1.
2. Update an artifact in place with
   `gh issue artifact edit <issue> <number> --body-file <file>`. Each edit is
   added to the artifact's version history. Never create a second `spec.md`,
   `plan.md` or `task.md`. To restore an earlier version, use
   `edit --restore-version <n>`.
3. Record a scope change in `spec.md`, and record the reason in the same edit.
   Keep `task.md` in step with the work: check off a step only after its
   verification has run.
4. Reference the issue from pull requests (`Closes #<n>` in the description) and
   from code comments that need design context
   (`https://github.com/cercova-studios/swe-term/issues/<n>`). Don't link to
   repository paths for plans or specs.
</during_work>

<close_out>
1. Before closing, check off every step in `task.md` or mark it dropped, with the
   reason. Make `spec.md` describe what was actually built.
2. Move durable lessons and rejected alternatives that will matter beyond this
   issue to the wiki, and link the wiki page from the issue.
3. Let the merged pull request close the issue. Close an abandoned issue with
   reason `not planned`, and leave its artifacts attached.
</close_out>

<safety>
- The repository is public, so issues and their artifacts are public. Exclude
  secrets, credentials, private data and raw run output.
- Create and edit issues and artifacts as part of work the user has asked you
  to plan or do. Ask before closing someone else's issue. Ask before deleting an
  artifact, because deletion can't be undone; edit or restore it instead.
- Issue artifacts are a GitHub public preview, and `gh issue artifact` requires
  gh 2.103.0 or later. If a command or flag stops matching this skill, check
  `gh issue artifact <command> --help` and report the difference.
</safety>

<success_criteria>
Report the issue URL and the number and name of each artifact you created or
edited. A draft that was not published stays labeled as a local draft, and
the report gives its path.
</success_criteria>

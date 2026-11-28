---
name: swe-term-wiki
description: Uses and maintains the swe-term GitHub Wiki during development and PR review. Use to find prior decisions, preserve design rationale or research, and verify authorized wiki edits and migrations.
---

<objective>
Make project rationale and research easy to find from the code and reviews
that use them. Keep current requirements governed by
[ARCHITECTURE.md](../../../ARCHITECTURE.md) and the
[documentation index](../../../docs/README.md#current-contracts).
</objective>

<quick_start>
Open the [swe-term Wiki](https://github.com/cercova-studios/swe-term/wiki) and
look up the component, decision, or hypothesis before writing new rationale
or reviewing a change to that boundary. Read the relevant section and check
its date, status, and source revision. If it matters to the decision, check
the cited claim against the current code or owning contract.
</quick_start>

<develop_and_review>
1. In development, bring forward the prior decision, the constraint that
   drove it, and any rejected approach that would otherwise be revisited.
   Link the relevant heading from the design note or PR. If a decision
   changes, record why and update the owning repo contract in the same
   code change where required.
2. In review, follow the evidence link and compare the cited revision with
   the revision under review. Put actionable defects in the review against
   the affected code. Flag gaps between historical evidence and current
   verification, including changed assumptions and unresolved failures.
3. At closeout, preserve a finding when it explains a decision, exposes a
   recurring failure mode, or saves a later contributor from repeating
   research. Keep a unit of work's spec, plan and tasks on its issue (see
   [`swe-term-work-items`](../swe-term-work-items/SKILL.md)). Report wiki
   updates as pending if publication is outside scope.
</develop_and_review>

<choose_where_to_write>
- Use the wiki for project philosophy, design rationale, tradeoffs,
  alternatives that were rejected, adjacent or comparative research, and
  dated lessons from development and review.
- Use the repo for current behavior, contributor setup, architecture
  constraints, safety and operating rules, tests, frozen specs, and inputs
  or receipts that tooling consumes.
- Use one issue per unit of work, with `spec.md`, `plan.md` and `task.md`
  artifacts, for specifications, plans and task lists. See
  [`swe-term-work-items`](../swe-term-work-items/SKILL.md).
- Use the experiment issue and its artifacts for individual runs and curated
  results. Keep [experiment inputs and local evidence](../../../experiments/README.md)
  under the repository contract. The wiki can summarize findings across
  experiments and link to the relevant project issues.
</choose_where_to_write>

<write_and_publish>
1. Update an existing page when it answers the same question. For a new page,
   choose a stable, descriptive title and add it to the relevant navigation
   if needed. Record the question, decision or finding, date and status,
   source revisions or evidence, and material limits. Mark superseded
   conclusions and link their replacement.
2. Check privacy and publication authorization before sending content to
   the public wiki. Exclude secrets, private data, raw runs, and details
   the sources do not license for publication.
3. For authorized local edits, clone the separate wiki into a fresh scratch
   checkout with `jj git clone https://github.com/cercova-studios/swe-term.wiki.git`.
   Confirm the remote, default bookmark, and current page content before
   editing. Review the wiki diff, fetch to detect intervening changes, and
   dry-run a push of only the wiki's default bookmark. Publish with a
   fast-forward and keep the code checkout out of that push.
   [GitHub wiki editing guide](https://docs.github.com/en/communities/documenting-your-project-with-wikis/adding-or-editing-wiki-pages)
4. Open the rendered pages signed out. Check page titles, relevant anchors,
   inbound navigation, and links to pinned repository evidence. On a move,
   verify the destination before replacing repository links or removing any
   authorized duplicates. If publishing fails, retain the draft. Correct an
   already published mistake in a new wiki revision and verify the result.
</write_and_publish>

<success_criteria>
Give the reader the exact page or heading and the decision it supports. For
a write, report the published page and wiki revision or the local draft
location. Preserve the links readers need to find the owning contract and
supporting evidence.
</success_criteria>

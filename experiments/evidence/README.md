# Curated experiment evidence

Each experiment may add a directory here only after reviewing raw runs for
secrets, proprietary data, incomplete terminal states, and misleading aggregate
metrics.

A publishable bundle has two parts. This directory holds the machine-read
part:

- mechanically derived component metrics and summaries; and
- selected redacted trajectories, receipts or stable artifact references.

The experiment's `[Experiment] <id>` issue holds the `evidence.md` artifact
with:

- the preregistered manifest and its digest;
- discordant-case analysis;
- a human-authored limitations section; and
- the accept, reject, or revise decision.

When the experiment is finished, its evidence directory moves to an archive
tag, and `reproduce.md` on the issue links to it. See "Archiving a finished
experiment" in [`../README.md`](../README.md).

Evidence is not an architecture decision. Promotion still requires an explicit
human decision and the corresponding architecture/documentation update.

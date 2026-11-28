# Documentation

Start with [usage](../README.md), the [architecture contract](../ARCHITECTURE.md),
and [contributor operations](../CONTRIBUTING.md).
[Distiller](../extensions/distiller/README.md) documents article extraction and ebook conversion.

## Current contracts

- [ARCHITECTURE.md](../ARCHITECTURE.md) owns layers, domain contracts, invariants,
  extension points, and the distinction between implemented behavior and accepted targets.
- [CONTRIBUTING.md](../CONTRIBUTING.md) owns setup, checks, Jujutsu, PR delivery and work items.
- [Mechanism ledger](core/MECHANISM_LEDGER.md) owns mechanism classification,
  shipping conditions, evidence requirements, and review rules.
- [Experiments](../experiments/README.md) owns specification, preregistration,
  isolation, cleanup and evidence-promotion rules. Executable specs, templates,
  runners, fixtures, schemas and tests stay with the code.
- [Drift baseline](reports/drift-baseline.json) is an executable operating baseline.
- [Cross-project ledger](cross-project/obsidian-agent.md) is the append-only
  request ledger shared with `obsidian-agent`.

## Designated development archive

Nothing in this archive is a current capability or verification claim.

- **Specs, plans, roadmap and backlog** are artifacts on
  [GitHub issues](https://github.com/cercova-studios/swe-term/issues). See the
  [swe-term-work-items skill](../.agents/skills/swe-term-work-items/SKILL.md).
- **Rationale, comparisons, paper research and the research summary** are in the
  [project wiki](https://github.com/cercova-studios/swe-term/wiki). See the
  [swe-term-wiki skill](../.agents/skills/swe-term-wiki/SKILL.md).
- **Experiment specs, results and evidence write-ups** are artifacts on the
  [`[Experiment] <id>` issues](https://github.com/cercova-studios/swe-term/issues?q=label%3Aexperiment). Manifests, fixtures, runners and
  machine-read evidence stay under [`experiments/`](../experiments/README.md).

General source-derived research lives in the source-insights library at
`~/.agents/knowledge/sources/`; local entry IDs are retained where cited.

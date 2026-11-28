# Contributing

`just` is the command surface. Jujutsu (`jj`) is the VCS. Pull requests are stacked with `gh stack link` against trunk **`dev`**.

Do not use raw `git`, `gh pr create`, or `gh stack init` / `add` / `submit`. Those fight colocated jj.

## Bootstrap

Same bar either path: `just doctor` must pass.

**Optional Nix** (reproducible tools, not a required contributor path):

```sh
nix develop
# or: nix develop -c just doctor
just setup
just doctor
```

The flake provides `go`, `just`, `jj`, `gh`, `rustc`, and `cargo`. It does not install the `gh stack` extension.

**Manual:**

1. Go at the version in `go.mod`
2. `just`, `jj`, and `gh` on `PATH`
3. Then:

```sh
just setup
just doctor
```

`just setup` colocate-inits jj in this Git checkout (creates local `.jj/`, not committed) and installs `github/gh-stack` if missing.

Set identity once (user-level, not in this repo):

```sh
jj config set --user user.name "Your Name"
jj config set --user user.email "you@example.com"
```

## Daily loop

```sh
just fetch
jj new dev@origin
# edit
jj diff
just test
just vet
just research-check   # only bites if you touched research/experiment records
jj commit -m "why this change exists"
jj bookmark create feat/short-name -r @-
```

Bookmark the immutable commit (`@-` after `jj commit`), not the empty working copy (`@`).

History surgery stays native jj: `describe`, `new`, `squash`, `edit`, `undo`. Do not wrap those in just recipes.

## Research and experiment hygiene

A change touching `docs/research/papers/` or `experiments/{specs,evidence}/`
must update
[`docs/reports/research-and-experiments-summary.md`](docs/reports/research-and-experiments-summary.md)
in the same commit. `scripts/check-research-summary.sh` enforces it at three
points, since jj has no commit hooks:

- `just research-check [rev]` runs it on a jj revision (default `@`, the
  working copy). Run it before `jj commit`.
- `just stack` runs it on every bookmark before pushing, so a layer that
  skipped the check cannot reach a PR.
- `just setup` installs a Git `pre-commit` hook (`.githooks/`, wired via
  `core.hooksPath`) for anyone committing through Git.

It's a mechanical check — did the summary file change at all — not a content
check; update the summary with what was actually found, citations included,
don't just touch it to pass the check. Bypass with `SKIP_RESEARCH_CHECK=1`
(or `git commit --no-verify`) for changes that carry no new finding (a typo
fix, a formatting pass).

## Stacked pull requests

One concern per bookmark. Chain layers with `jj new`. List bookmarks **bottom to top**.

```sh
jj new dev@origin
# layer 1
jj commit -m "Add config merge denylist"
jj bookmark create feat/config-denylist -r @-

# layer 2
jj commit -m "Stream completion protocol in the TUI"
jj bookmark create feat/tui-stream -r @-

just stack feat/config-denylist feat/tui-stream
```

`just stack` pushes with `--allow-new` and runs `gh stack link --base dev --open`. A single-layer change still goes through `just stack`, never `gh pr create`.

To add layers later, pass the **full** bottom-to-top list (bookmark names and/or existing PR numbers):

```sh
just stack feat/config-denylist feat/tui-stream feat/status-line
# or: gh stack link --base dev --open 12 13 feat/status-line
```

After merge:

```sh
just fetch
jj rebase -d dev@origin
```

Do not force-push `dev`.

## Tests

Land a `*_test.go` only when it locks:

1. **Fail-closed combinatorics** — merge order, denylist, credential rejection, unknown provider, stream completion protocol, usage/cost that must not silently lie.
2. **User-journey e2e** — mock provider, no live keys. Assert observable behavior, not helpers.

Do not land helper, constructor, mapper, formatter, ranking, or string-snapshot tests. Scratch tests locally; delete them unless they meet (1) or (2). `just test` staying green is not a reason to keep a file.

## Anti-patterns

- `git add` / `git commit` / `git push`
- `gh pr create`
- `gh stack init` / `add` / `submit` (git-checkout workflow)
- Bookmarking `@` while it is still the dirty working copy
- Force-pushing `dev`
- Treating the Nix flake as required, or mise as the Go version manager (Go lives in `go.mod`)

## Work items

Each unit of work (feature, fix, refactor, experiment, migration) is one GitHub
issue. Its specification, plan and task list are issue artifacts named
`spec.md`, `plan.md` and `task.md`. They are not repository files. The
[`swe-term-work-items`](.agents/skills/swe-term-work-items/SKILL.md) skill gives
the commands and conventions. Reference the issue from the pull request with
`Closes #<n>`.

## Documentation placement

Keep usage, setup, current interfaces, architecture and operating rules beside
the code. Lead READMEs with useful examples and describe supported prerequisites
and bounds. Keep tests, runnable examples, schemas, licenses, experiment execution
contracts and safety/recovery rules with their owners.

The [documentation index](docs/README.md#designated-development-archive) designates
the existing planning and historical-evidence paths as the development archive.
Put plans, TODOs, design history and detailed validation/provenance there; link
from current guides. Preserve status, source identity and limitations. The running
summary stays at its gated path; frozen experiment metadata is not silently rewritten.
Historical tests do not imply current verification. Check privacy before publishing
archive material. Wiki publication and commits still require their usual authorization.

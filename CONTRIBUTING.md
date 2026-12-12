# Contributing

`just` is the command surface. Jujutsu (`jj`) is the VCS. Development is trunk-based: **`main`** is the only long-lived branch, and every change reaches it as a short-lived pull request that passes CI.

Do not use raw `git`, raw `gh pr create`, or `gh stack init` / `add` / `submit`. Those fight colocated jj; `just pr` wraps what is needed.

## Bootstrap

Same bar either path: `just doctor` must pass.

**Optional Nix** (reproducible tools, not a required contributor path):

```sh
nix develop
# or: nix develop -c just doctor
just setup
just doctor
```

The flake provides `go`, `just`, `jj`, `gh`, `rustc`, `cargo`, and `nodejs`. It does not install the `gh stack` extension.

**Manual:**

1. Go at the version in `go.mod`
2. A stable Rust toolchain with `cargo`, for the `engine/` tests in `just ci`
3. Node.js with `npm`, for the TypeScript adapter those tests run
4. `just`, `jj`, and `gh` on `PATH`
5. Then:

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
jj new main@origin
# edit
jj diff
just ci
jj commit -m "why this change exists"
jj bookmark create feat/short-name -r @-
just pr feat/short-name
```

Keep a change small enough to review and merge within a day. Unfinished
behavior lands disabled or unreachable rather than waiting on a long-lived
branch.

Bookmark the immutable commit (`@-` after `jj commit`), not the empty working copy (`@`).

History surgery stays native jj: `describe`, `new`, `squash`, `edit`, `undo`. Do not wrap those in just recipes.

## Go complexity feedback

Run `just go-complexity` from the workspace while editing Go. Put
`archgraph-mcp` on `PATH` or set `ARCHGRAPH_BIN` to the full path of your local
ArchGraph executable. If you use the ArchGraph MCP server, use that same
executable. The report compares the current `jj diff` and shows
cyclomatic complexity, cognitive complexity, and nesting before and after each
changed declaration. Added and removed declarations show `-` for the absent
side. The location refers to the current file, or the old file for a removal.

Run `just go-complexity 0` for all rows. Score increases are advisory. An error
means the report could not be produced. The command creates throwaway snapshots
of changed Go files for ArchGraph and uses the usual Jujutsu working-copy snapshot.

## Go self-edit recovery fixture

Run `just self-edit-baseline` on macOS or Linux. It uses a deterministic
provider, a temporary copy of a swe-term Go file, and a private tool journal.
It checks process restart, timeout, and retrieval of truncated output.
The shell command is a fixed fixture with known effects.

## Research and experiment records

When research or an experiment produces a finding, add it with citations to the
wiki's [research and experiments summary](https://github.com/cercova-studios/swe-term/wiki/Research-and-Experiments-Summary)
before the work item closes. Paper discovery follows the
[`swe-term-paper-discovery`](.agents/skills/swe-term-paper-discovery/SKILL.md)
skill and publishes its packets to the wiki.

## Pull requests

`just pr feat/short-name` pushes the bookmark and opens a PR against `main`,
titled from the commit description. Re-running it after new commits updates the
existing PR.

`main` is protected: a PR merges only when the `ci` check (`just ci` in
`.github/workflows/ci.yml`) passes, and history stays linear (squash or rebase
merge). Never force-push `main`.

### Stacked pull requests

Stack only when changes depend on each other. One concern per bookmark. Chain layers with `jj new`. List bookmarks **bottom to top**.

```sh
jj new main@origin
# layer 1
jj commit -m "Add config merge denylist"
jj bookmark create feat/config-denylist -r @-

# layer 2
jj commit -m "Stream completion protocol in the TUI"
jj bookmark create feat/tui-stream -r @-

just pr feat/config-denylist feat/tui-stream
```

With more than one bookmark, `just pr` runs `gh stack link --base main --open`.
To add layers later, pass the **full** bottom-to-top list (bookmark names and/or existing PR numbers):

```sh
just pr feat/config-denylist feat/tui-stream feat/status-line
# or: gh stack link --base main --open 12 13 feat/status-line
```

After merge:

```sh
just fetch
jj rebase -d main@origin
```

## Tests

Land a `*_test.go` only when it locks:

1. **Fail-closed combinatorics** — merge order, denylist, credential rejection, unknown provider, stream completion protocol, usage/cost that must not silently lie.
2. **User-journey e2e** — mock provider, no live keys. Assert observable behavior, not helpers.

Do not land helper, constructor, mapper, formatter, ranking, or string-snapshot tests. Scratch tests locally; delete them unless they meet (1) or (2). `just test` staying green is not a reason to keep a file.

## Anti-patterns

- `git add` / `git commit` / `git push`
- Raw `gh pr create` (use `just pr`)
- `gh stack init` / `add` / `submit` (git-checkout workflow)
- Bookmarking `@` while it is still the dirty working copy
- Long-lived feature or integration branches; force-pushing `main`
- Treating the Nix flake as required, or mise as the Go version manager (Go lives in `go.mod`)

## Work items

Each unit of work (feature, fix, refactor, experiment, migration) is one GitHub
issue. Its specification, plan and task list are issue artifacts named
`spec.md`, `plan.md` and `task.md`. They are not repository files. The
[`swe-term-work-items`](.agents/skills/swe-term-work-items/SKILL.md) skill gives
the commands and conventions. Reference the issue from the pull request with
`Closes #<n>`.

## Agent skills and custom agents

Project skills live in `.agents/skills/<name>/SKILL.md`. Codex, OpenCode and
GitHub Copilot CLI read that directory directly. Claude Code reads it through
the `.claude/skills` symlink.

Custom agents hold only a persona and point at a skill for the process, such
as the reviewers that use
[`swe-term-code-review`](.agents/skills/swe-term-code-review/SKILL.md). Edit the
source in `.agents/agents/<name>.md`, then run `just agents` to render the
`.claude/agents/`, `.codex/agents/`, `.opencode/agents/` and `.github/agents/`
files. Commit the rendered files with the source; `just agents-check` fails
when they drift.

## Documentation placement

Keep usage, setup, current interfaces, architecture and operating rules beside
the code. Lead READMEs with useful examples and describe supported prerequisites
and bounds. Keep tests, runnable examples, schemas, licenses, experiment execution
contracts and safety/recovery rules with their owners.

Put specs, plans and TODOs on the work item's issue (see [Work items](#work-items)).
Put design history, comparisons and detailed validation/provenance in the
[project wiki](https://github.com/cercova-studios/swe-term/wiki); link from current guides. Preserve status, source
identity and limitations. Frozen experiment metadata is not silently rewritten.
Historical tests do not imply current verification. Check privacy before publishing
archive material. Wiki publication and commits still require their usual authorization.

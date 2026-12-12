# Command surface for humans and agents. Prefer `just <recipe>` over ad hoc flags.
# Go version lives in go.mod. Optional Nix: `nix develop`.

set shell := ["sh", "-eu", "-c"]
export PAGER := "cat"

default:
    @just --list

[private]
need bin:
    command -v {{bin}} >/dev/null || { printf 'missing: %s\n' '{{bin}}' >&2; exit 1; }

doctor: (need "just") (need "go") (need "cargo") (need "npm") (need "jj") (need "gh")
    go version
    cargo --version
    npm --version
    jj --version
    gh --version
    if gh stack --help >/dev/null 2>&1; then printf 'gh stack: ok\n'; else printf 'warning: gh stack extension missing; run just setup\n' >&2; fi

setup:
    #!/usr/bin/env sh
    set -eu
    if [ ! -d .jj ]; then
        jj git init --colocate
    fi
    if ! gh stack --help >/dev/null 2>&1; then
        gh extension install github/gh-stack
    fi

test:
    go test ./...

# Rust CPG engine: a sibling Cargo workspace that `go test` does not reach.
# Its acceptance suite runs the TypeScript adapter, so install that adapter's pinned deps first.
engine-test:
    npm ci --prefix engine/adapters/ts --no-audit --no-fund
    cargo test --locked --manifest-path engine/Cargo.toml

vet:
    go vet ./...

fmt:
    go fmt ./...

run *args:
    go run . {{args}}

# Create and validate VCS-neutral research experiment specifications.
# quote() shell-escapes the id before interpolation. The default shell is
# `sh -c`, so an unquoted {{id}} is parsed by the shell before experimentctl
# can reject it.
experiment-new id:
    go run ./cmd/experimentctl new {{quote(id)}}

experiment-validate id:
    go run ./cmd/experimentctl validate {{quote(id)}}

experiment-ready id:
    go run ./cmd/experimentctl ready {{quote(id)}}

# For a generated source, pass the generator's output directory as `out`.
experiment-digest id out="":
    go run ./cmd/experimentctl digest {{quote(id)}} {{ if out == "" { "" } else { quote(out) } }}

experiment-list:
    go run ./cmd/experimentctl list

# Continuous drift sensor: compare codebase health signals against the
# recorded baseline. Reports by default; `just drift-strict` fails on
# regression. Not a commit gate — run it on a schedule or on demand.
drift:
    go run ./cmd/drift

drift-strict:
    go run ./cmd/drift -strict

# Accept current values as the new baseline. Explain why in the commit message.
drift-accept:
    go run ./cmd/drift -update

# Check the local self-edit fixture, process recovery, and bounded outcomes.
self-edit-baseline:
    go test ./agent -run '^Test(LoopSelfEditJourney|SelfEditCrashRecovery|BoundedSelfEditOutcomes)$' -count=1 -v

# Report ArchGraph scores for Go functions changed in the current jj diff.
go-complexity limit="30":
    go run ./cmd/go-complexity -limit {{quote(limit)}}

# Render .agents/agents/*.md into Claude Code, Codex, OpenCode and Copilot CLI agent files.
agents:
    python3 scripts/agents.py

# Fail if a rendered agent file is missing, hand-edited or orphaned.
agents-check:
    python3 scripts/agents.py --check

fetch:
    jj git fetch

# Push bookmarks and open pull requests against trunk `main`.
# One bookmark opens a plain PR titled from its commit description; several
# (bottom to top) form a GitHub stack. Re-running updates what exists.
# usage: just pr feat/x        just pr layer1 layer2
pr +bookmarks:
    #!/usr/bin/env sh
    set -eu
    for b in {{bookmarks}}; do jj --no-pager git push --bookmark "$b"; done
    set -- {{bookmarks}}
    if [ "$#" -gt 1 ]; then exec gh stack link --base main --open "$@"; fi
    if gh pr view "$1" --json url --jq .url 2>/dev/null; then exit 0; fi
    desc=$(jj --no-pager log -r "$1" --no-graph -T description)
    gh pr create --base main --head "$1" \
        --title "$(printf '%s\n' "$desc" | head -n 1)" \
        --body "$(printf '%s\n' "$desc" | tail -n +3)"

experiment-validate-all:
    go run ./cmd/experimentctl list | cut -f1 | while read -r id; do go run ./cmd/experimentctl validate "$id"; done

# drift reports but does not fail (see `drift` above).
# The merge gate: CI runs exactly this. Run it before `just pr`.
ci: vet test engine-test agents-check experiment-validate-all drift


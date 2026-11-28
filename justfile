# Command surface for humans and agents. Prefer `just <recipe>` over ad hoc flags.
# Go version lives in go.mod. Optional Nix: `nix develop`.

set shell := ["sh", "-eu", "-c"]
export PAGER := "cat"

default:
    @just --list

[private]
need bin:
    command -v {{bin}} >/dev/null || { printf 'missing: %s\n' '{{bin}}' >&2; exit 1; }

doctor: (need "just") (need "go") (need "jj") (need "gh")
    go version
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

# Render .agents/agents/*.md into Claude Code, Codex, OpenCode and Copilot CLI agent files.
agents:
    python3 scripts/agents.py

# Fail if a rendered agent file is missing, hand-edited or orphaned.
agents-check:
    python3 scripts/agents.py --check

fetch:
    jj git fetch

# Push bookmarks (bottom to top) and open/update a GitHub stack against trunk `dev`.
# usage: just stack layer1 layer2
stack +bookmarks:
    for b in {{bookmarks}}; do jj --no-pager git push --bookmark "$b"; done
    gh stack link --base dev --open {{bookmarks}}


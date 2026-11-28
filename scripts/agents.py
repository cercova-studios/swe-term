"""Render .agents/agents/*.md into each coding tool's custom-agent format.

Usage: python3 scripts/agents.py [--check]

Source: .agents/agents/<name>.md with `name`, `description` and `skills`
(comma-separated) frontmatter and a persona body. Every agent is a read-only
reviewer: Codex agents inherit the session sandbox, so
the read-only rule lives in the swe-term-code-review skill. Outputs:
  .claude/agents/<name>.md          Claude Code (preloads `skills`)
  .codex/agents/<name>.toml         Codex
  .opencode/agents/<name>.md        OpenCode
  .github/agents/<name>.agent.md    GitHub Copilot CLI
--check exits 1 when an output is missing, stale or orphaned.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".agents/agents"
HEADER = "generated from .agents/agents/{name}.md by scripts/agents.py; edit the source"


def parse(path):
    _, front, body = path.read_text().split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    meta["skills"] = [s.strip() for s in meta.get("skills", "").split(",") if s.strip()]
    return meta, body.strip() + "\n"


def md(fields, body, name):
    lines = [f"{k}: {json.dumps(v)}" for k, v in fields.items()]  # JSON strings are valid YAML
    return f"---\n# {HEADER.format(name=name)}\n" + "\n".join(lines) + "\n---\n" + body


def render(meta, body):
    name, desc = meta["name"], meta["description"]
    if "'''" in body:
        sys.exit(f"{name}: body must not contain ''' (TOML literal string)")
    claude = {"name": name, "description": desc, "tools": "Read, Grep, Glob, Bash"}
    if meta["skills"]:
        claude["skills"] = meta["skills"]
    return {
        f".claude/agents/{name}.md": md(claude, body, name),
        f".codex/agents/{name}.toml": (
            f"# {HEADER.format(name=name)}\nname = {json.dumps(name)}\n"
            f"description = {json.dumps(desc)}\n"
            f"developer_instructions = '''\n{body}'''\n"),
        f".opencode/agents/{name}.md": md(
            {"description": desc, "mode": "subagent",
             "permissions": [{"action": "edit", "resource": "*", "effect": "deny"}]},
           body, name),
        f".github/agents/{name}.agent.md": md(
            {"name": name, "description": desc, "tools": ["read", "grep", "glob", "execute"],
             "include-custom-instructions": True}, body, name),
    }


def main(check):
    want = {}
    for src in sorted(SRC.glob("*.md")):
        want.update(render(*parse(src)))
    dirs = {Path(p).parent for p in want}
    have = {str(p.relative_to(ROOT)) for d in dirs for p in (ROOT / d).glob("*")
            if p.is_file() and HEADER.split("{")[0] in p.read_text()}
    stale = sorted(p for p, text in want.items()
                   if not (ROOT / p).exists() or (ROOT / p).read_text() != text)
    orphans = sorted(have - set(want))
    if check:
        for p in stale + orphans:
            print(f"out of date: {p}", file=sys.stderr)
        sys.exit(1 if stale or orphans else 0)
    for p in stale:
        (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / p).write_text(want[p])
        print(f"wrote {p}")
    for p in orphans:
        (ROOT / p).unlink()
        print(f"removed {p}")


if __name__ == "__main__":
    main("--check" in sys.argv[1:])

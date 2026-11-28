# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["tree-sitter==0.25.2", "tree-sitter-typescript==0.23.2"]
# ///
"""Build the frozen fixture for code-search-sqlite-vec-zod.

Usage: uv run generate.py <zod>/packages/zod/src <out-dir>

Writes <out-dir>/corpus/ (JSDoc of every qualifying declaration blanked
byte-for-byte, so line numbers are unchanged), queries.jsonl and gold.jsonl.
Deterministic for a given input tree; refuses to overwrite an existing out-dir.
"""
import json
import random
import re
import sys
from pathlib import Path

import tree_sitter_typescript as tsts
from tree_sitter import Language, Parser

SEED = 20261128
MAX_QUERIES = 200
MIN_QUERIES = 50
MIN_WORDS = 6
EXPECTED_FILES = 324  # zod 5ff9566 packages/zod/src, as in the Fleet CPG spike

DECL_KINDS = {
    "function_declaration", "method_definition", "class_declaration",
    "abstract_class_declaration", "interface_declaration",
    "type_alias_declaration", "enum_declaration",
}


def name_tokens(name: str) -> set[str]:
    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)
    return {p.lower() for p in parts} | {name.lower()}


def first_sentence(comment: str) -> str:
    body = re.sub(r"^/\*\*|\*/$", "", comment.strip())
    lines = [re.sub(r"^\s*\*\s?", "", ln) for ln in body.splitlines()]
    prose = []
    for ln in lines:
        if ln.lstrip().startswith("@"):  # block tags end the description
            break
        prose.append(ln)
    text = " ".join(prose)
    text = re.sub(r"\{@\w+[^}]*\}", " ", text)  # inline tags: {@link X}
    text = re.sub(r"`[^`]*`", " ", text)  # code spans
    text = re.sub(r"\s+", " ", text).strip()
    m = re.search(r"[.!?](\s|$)", text)
    return text[: m.start() + 1] if m else text


def make_query(comment: str, name: str) -> str:
    drop = name_tokens(name)
    words = [w for w in first_sentence(comment).split()
             if re.search(r"\w", w) and re.sub(r"\W", "", w).lower() not in drop]
    return " ".join(words)


def candidates(src: bytes, root):
    """Yield (comment_node, decl_node, name) for JSDoc directly above a decl."""
    def walk(node):
        target = node
        decl = node
        if node.type == "export_statement":
            decl = node.child_by_field_name("declaration")
        if decl is not None and target.parent is not None:
            name = None
            if decl.type in DECL_KINDS:
                n = decl.child_by_field_name("name")
                name = n and src[n.start_byte:n.end_byte].decode()
            elif decl.type == "lexical_declaration" and target.parent.type == "program" \
                    and src[decl.start_byte:decl.start_byte + 5] == b"const":
                declarators = [c for c in decl.named_children if c.type == "variable_declarator"]
                if len(declarators) == 1:
                    n = declarators[0].child_by_field_name("name")
                    if n is not None and n.type == "identifier":
                        name = src[n.start_byte:n.end_byte].decode()
            prev = target.prev_named_sibling
            if name and prev is not None and prev.type == "comment" \
                    and src[prev.start_byte:prev.start_byte + 3] == b"/**" \
                    and target.start_point[0] - prev.end_point[0] <= 1:
                yield prev, decl, name
        for child in node.named_children:
            yield from walk(child)
    yield from walk(root)


def main(src_dir: Path, out: Path) -> None:
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    files = sorted(p.relative_to(src_dir).as_posix() for p in src_dir.rglob("*.ts"))
    if len(files) != EXPECTED_FILES:
        sys.exit(f"expected {EXPECTED_FILES} .ts files, found {len(files)}: wrong revision?")

    parser = Parser(Language(tsts.language_typescript()))
    sources, items = {}, []
    for rel in files:
        src = (src_dir / rel).read_bytes()
        sources[rel] = bytearray(src)
        for comment, decl, name in candidates(src, parser.parse(src).root_node):
            text = src[comment.start_byte:comment.end_byte].decode()
            items.append({
                "file": rel, "line_start": decl.start_point[0] + 1,
                "line_end": decl.end_point[0] + 1,
                "comment": (comment.start_byte, comment.end_byte),
                "text": make_query(text, name),
            })

    # Blank every qualifying block, sampled or not: an unsampled twin (zod
    # ships v3 and v4 copies) would otherwise leak a near-verbatim answer.
    for it in items:
        buf = sources[it["file"]]
        a, b = it["comment"]
        buf[a:b] = bytes(c if c == 0x0A else 0x20 for c in buf[a:b])

    counts = {}
    for it in items:
        counts[it["text"]] = counts.get(it["text"], 0) + 1
    # A query text shared by several declarations has more than one right
    # answer but one gold span; drop it rather than score a correct hit as a miss.
    pool = [it for it in items
            if len(it["text"].split()) >= MIN_WORDS and counts[it["text"]] == 1]
    pool.sort(key=lambda it: (it["file"], it["line_start"]))
    if len(pool) < MIN_QUERIES:
        sys.exit(f"only {len(pool)} qualifying queries (< {MIN_QUERIES}): spec returns to draft")
    sample = random.Random(SEED).sample(pool, min(MAX_QUERIES, len(pool)))

    for rel, buf in sources.items():
        dest = out / "corpus" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bytes(buf))
    with open(out / "queries.jsonl", "w") as q, open(out / "gold.jsonl", "w") as g:
        for i, it in enumerate(sample, 1):
            qid = f"q{i:03d}"
            q.write(json.dumps({"id": qid, "text": it["text"]}) + "\n")
            g.write(json.dumps({"id": qid, "file": it["file"],
                                "line_start": it["line_start"], "line_end": it["line_end"]}) + "\n")
    print(json.dumps({"declarations_with_jsdoc": len(items), "qualifying": len(pool),
                      "dropped_duplicate_text": sum(1 for it in items if counts[it["text"]] > 1),
                      "sampled": len(sample)}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["sentence-transformers==5.1.1"]
# ///
"""Treatment index producer and query client for code-search-sqlite-vec-zod.

Run with uv-managed Python: its sqlite3 module can load extensions.

  produce_index.py index <corpus-dir> <defs.jsonl> <out-dir> --extension <vec0> --revision <label>
      Build <out-dir>/index.db and config.json for the sqlite-vec search-lab
      adapter. One document per cpg-lowering-typescript def span (identical
      spans kept once); body = the span's exact bytes; MiniLM float32
      embeddings, L2-normalized; FTS5 over the body; source_spans enabled.
      Refuses an existing out-dir.

  produce_index.py search <config> <search-lab-bin> <text>
  produce_index.py search <config> <search-lab-bin> --queries <queries.jsonl>
      Embed the query text with the same model, translate it to an FTS5 OR of
      quoted word tokens, and run a hybrid search (candidates 50, limit 10).
      Prints one search-lab result line per query, tagged with the query id.
"""
import json
import re
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSIONS = 384
CORPUS = "zod"
TENANT = "zod"
CANDIDATES = 50
LIMIT = 10
MAX_ROWS = 10_000  # search-lab admission limit per mapping


def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")


def embed(m, texts):
    return m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)


def spans(corpus: Path, defs_path: Path):
    """Yield (path, byte_start, byte_end, key) per distinct def span, sorted."""
    lines_cache = {}
    seen = {}
    for line in defs_path.read_text().splitlines():
        d = json.loads(line)
        path = d["file"]
        if path not in lines_cache:
            content = (corpus / path).read_bytes()
            starts = [0] + [i + 1 for i, b in enumerate(content) if b == 0x0A]
            if starts[-1] == len(content):
                starts.pop()  # a trailing newline belongs to the last line
            lines_cache[path] = (content, starts)
        content, starts = lines_cache[path]
        first, last = d["line_start"], d["line_end"]
        if not 1 <= first <= last <= len(starts):
            sys.exit(f"def {path}:{first}-{last} outside the file's {len(starts)} lines")
        start = starts[first - 1]
        end = starts[last] if last < len(starts) else len(content)
        seen.setdefault((path, start, end), f"{path}:{d['name']}:{first}")
    for (path, start, end), key in sorted(seen.items()):
        yield path, start, end, key, lines_cache[path][0]


def index(corpus: Path, defs_path: Path, out: Path, extension: Path, revision: str):
    out.mkdir(parents=True)  # fails if it exists
    rows = list(spans(corpus, defs_path))
    if not rows or len(rows) > MAX_ROWS:
        sys.exit(f"{len(rows)} spans; search-lab admits 1..{MAX_ROWS}")
    bodies = [content[s:e].decode("utf-8") for _, s, e, _, content in rows]
    vectors = embed(model(), bodies)
    db = sqlite3.connect(out / "index.db")
    db.enable_load_extension(True)
    db.load_extension(str(extension.resolve()))
    db.enable_load_extension(False)
    db.executescript(f"""
      create table documents(id integer primary key, document_id text, tenant text,
        valid_from integer, valid_to integer, invalidated_at integer, source_id text,
        body text, start_ms integer, end_ms integer,
        file_id integer, byte_start integer, byte_end integer);
      create virtual table vectors using vec0(embedding float[{DIMENSIONS}]);
      create virtual table lexical using fts5(body);
      create table edges(src integer, dst integer);
      create table source_files(id integer primary key, path text, revision text, content blob);
    """)
    file_ids = {}
    with db:
        for doc_id, ((path, start, end, key, content), body, vector) in enumerate(
                zip(rows, bodies, vectors), start=1):
            if path not in file_ids:
                file_ids[path] = len(file_ids) + 1
                db.execute("insert into source_files values (?,?,?,?)",
                           (file_ids[path], path, revision, content))
            db.execute("insert into documents values (?,?,?,0,null,null,?,?,0,0,?,?,?)",
                       (doc_id, key, TENANT, path, body, file_ids[path], start, end))
            db.execute("insert into lexical(rowid, body) values (?,?)", (doc_id, body))
            db.execute("insert into vectors(rowid, embedding) values (?,?)",
                       (doc_id, struct.pack(f"<{DIMENSIONS}f", *vector)))
    db.close()
    config = {"database": "index.db", "extension": str(extension.resolve()), "corpora": {CORPUS: {
        "documents": "documents", "vectors": "vectors", "fts": "lexical", "edges": "edges",
        "tenant": TENANT, "as_of": 1, "dimensions": DIMENSIONS,
        "source_spans": {"repository": "zod", "files": "source_files"}}}}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"documents": len(rows), "files": len(file_ids)}))


def fts_query(text: str) -> str:
    """FTS5 OR of quoted word tokens: raw prose is not valid FTS5 syntax."""
    tokens = sorted(set(re.findall(r"\w+", text.lower())))
    return " OR ".join(f'"{t}"' for t in tokens)


def search(config: Path, binary: Path, queries):
    vectors = embed(model(), [q["text"] for q in queries])
    records = "".join(
        json.dumps({"op": "search", "corpus": CORPUS, "args": {
            "mode": "hybrid", "text": fts_query(q["text"]), "vector": [float(x) for x in v],
            "candidates": CANDIDATES, "limit": LIMIT}}) + "\n"
        for q, v in zip(queries, vectors))
    done = subprocess.run([str(binary), "--config", str(config), "cli"], input=records,
                          capture_output=True, text=True)
    results = done.stdout.splitlines()
    if done.returncode != 0 or len(results) != len(queries):
        sys.stderr.write(done.stderr)
        sys.exit(f"search-lab exit {done.returncode}, {len(results)} results for {len(queries)} queries")
    for q, line in zip(queries, results):
        print(json.dumps({"id": q["id"], "result": json.loads(line)}))


def main(argv):
    if len(argv) == 8 and argv[0] == "index" and argv[4] == "--extension" and argv[6] == "--revision":
        index(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[5]), argv[7])
    elif len(argv) == 5 and argv[0] == "search" and argv[3] == "--queries":
        queries = [json.loads(l) for l in Path(argv[4]).read_text().splitlines()]
        search(Path(argv[1]), Path(argv[2]), queries)
    elif len(argv) == 4 and argv[0] == "search":
        search(Path(argv[1]), Path(argv[2]), [{"id": "adhoc", "text": argv[3]}])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

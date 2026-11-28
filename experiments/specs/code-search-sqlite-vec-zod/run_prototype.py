"""Runner for code-search-sqlite-vec-zod. Standard library only.

  python3 run_prototype.py setup
      Network phase. Under experiments/runs/<id>/cache/: clone zod and the
      sqlite-vec fork at their pinned revisions, build vec0, search-lab and the
      cpg `defs` example, sync the locked Python environments, download the
      MiniLM weights and codesearch's default model, and record tool identities.
      Rerunning skips completed steps.

  python3 run_prototype.py control|treatment
      Trial phase; makes no network requests. Regenerates the fixture into a
      fresh temporary directory, aborts unless its digest equals the manifest's
      source.content_digest and every binary matches the manifest or setup
      identities, then runs the manifest's repetitions. Each repetition gets a
      fresh corpus copy and HOME and records indexing time, peak RSS (macOS
      /usr/bin/time -l), index size, the raw per-query output, hyperfine latency
      on the first 10 queries, and (treatment) the stale-citation check.

Writes experiments/runs/<id>/<UTC time>-<variant>/ with events.jsonl and a
terminal.json whose outcome is complete, aborted, error or interrupted. The
temporary directory is removed only after a complete run.
"""
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ID = "code-search-sqlite-vec-zod"
SPEC = Path(__file__).resolve().parent
ROOT = SPEC.parents[2]
RUNS = ROOT / "experiments" / "runs" / ID
CACHE = RUNS / "cache"
MANIFEST = json.loads((SPEC / "manifest.json").read_text())
ZOD = ("https://github.com/colinhacks/zod", "5ff9566508e6c95873d2648a5bdcc3a371f1b757")
FORK = ("https://github.com/cercova-studios/sqlite-vec", "91a410e6f2cca51caf7574ca28c696898f009797")
GENERATE = SPEC / "fixtures" / "generate.py"
PRODUCE = SPEC / "fixtures" / "produce_index.py"
LATENCY_QUERIES = 10
CODESEARCH_MODEL = "minilm-l6-q"  # `index` default; `setup` defaults to another model
UV_ENV = {**os.environ, "UV_PYTHON_PREFERENCE": "only-managed"}


class Abort(Exception):
    """A manifest abort condition: record it, never retry under this run."""


def run(argv, **kw):
    return subprocess.run([str(a) for a in argv], check=True, **kw)


def output(argv, **kw):
    return run(argv, capture_output=True, text=True, **kw).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def script_python(script: Path, offline: bool) -> str:
    flags = ["--offline"] if offline else []
    run(["uv", "sync", "-q", "--locked", *flags, "--script", script], env=UV_ENV)
    return output(["uv", "python", "find", "--script", script], env=UV_ENV)


def config(variant: str) -> dict:
    return next(v for v in MANIFEST["variants"] if v["name"] == variant)["config"]


def checkout(url: str, rev: str, dest: Path) -> None:
    if not dest.exists():
        run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, dest])
    run(["git", "-C", dest, "checkout", "-q", "--detach", rev])
    if output(["git", "-C", dest, "rev-parse", "HEAD"]) != rev:
        sys.exit(f"{dest} is not at {rev}")


def paths() -> dict:
    fork = CACHE / "sqlite-vec"
    return {
        "zod": CACHE / "zod" / "packages" / "zod" / "src",
        "vec0": fork / "dist" / ("vec0.dylib" if sys.platform == "darwin" else "vec0.so"),
        "search_lab": fork / "examples/search-lab/target/release/sqlite-vec-search-lab",
        "defs": CACHE / "bin" / "defs",
        "codesearch": Path(shutil.which("codesearch") or "codesearch").resolve(),
        "codesearch_home": CACHE / "codesearch-home",
        "hf_home": CACHE / "hf",
    }


def models_dir(home: Path) -> Path:
    return home / ".codesearch" / "models"


def file_set(path: Path) -> set:
    return {(str(f.relative_to(path)), f.stat().st_size) for f in path.rglob("*") if f.is_file()}


def setup() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = paths()
    checkout(*ZOD, CACHE / "zod")
    fork = CACHE / "sqlite-vec"
    checkout(*FORK, fork)
    if not (fork / "vendor" / "sqlite3ext.h").exists():
        run(["bash", "scripts/vendor.sh"], cwd=fork)  # pinned SQLite 3.45.3 amalgamation
    run(["make", "loadable"], cwd=fork)
    run(["cargo", "build", "-q", "--release", "--locked",
         "--manifest-path", fork / "examples/search-lab/Cargo.toml"])
    run(["cargo", "build", "-q", "--release", "--locked", "--manifest-path", ROOT / "engine/Cargo.toml",
         "-p", "cpg-lowering-typescript", "--example", "defs"])
    p["defs"].parent.mkdir(exist_ok=True)
    shutil.copy2(ROOT / "engine/target/release/examples/defs", p["defs"])
    script_python(GENERATE, offline=False)
    python = script_python(PRODUCE, offline=False)
    run([python, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import produce_index; produce_index.model()",
         PRODUCE.parent], env={**os.environ, "HF_HOME": str(p["hf_home"])})
    # `codesearch setup` is a stub at d0ec3047 (src/cli/setup.rs); the model is
    # downloaded by the first `index`, so index a one-file warm-up directory.
    warm = CACHE / "codesearch-warmup"
    if not models_dir(p["codesearch_home"]).exists():
        shutil.rmtree(warm, ignore_errors=True)
        warm.mkdir(parents=True)
        (warm / "warm.ts").write_text("export function warm(): number { return 1; }\n")
        p["codesearch_home"].mkdir(exist_ok=True)
        run([p["codesearch"], "-q", "index"], cwd=warm,
            env={"PATH": os.environ["PATH"], "HOME": str(p["codesearch_home"])})
        shutil.rmtree(warm)
    if not any(models_dir(p["codesearch_home"]).iterdir()):
        sys.exit("codesearch warm-up index downloaded no model")
    identities = {
        "codesearch": {"path": str(p["codesearch"]), "sha256": sha256(p["codesearch"]),
                       "version": output([p["codesearch"], "--version"]).split()[-1]},
        "vec0": sha256(p["vec0"]),
        "search_lab": sha256(p["search_lab"]),
        "defs": sha256(p["defs"]),
        "sqlite_amalgamation": sha256(fork / "vendor" / "sqlite3.c"),
        "fork_revision": FORK[1],
        "zod_revision": ZOD[1],
        "embedding_model": config("treatment")["embedding_model_revision"],
        "hyperfine": output(["hyperfine", "--version"]),
        "uv": output(["uv", "--version"]),
        "platform": output(["uname", "-a"]),
    }
    (CACHE / "identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    print(json.dumps(identities, indent=2))


def timed(argv, cwd, env) -> dict:
    """Run argv under /usr/bin/time -l; return wall ms and peak RSS bytes."""
    start = time.monotonic()
    done = subprocess.run(["/usr/bin/time", "-l", *map(str, argv)], cwd=cwd, env=env,
                          capture_output=True, text=True)
    wall = round((time.monotonic() - start) * 1000)
    if done.returncode != 0:
        raise Abort(f"{argv[0]} exited {done.returncode}: {done.stderr[-2000:]}")
    rss = re.search(r"(\d+)\s+maximum resident set size", done.stderr)
    if not rss:
        raise Abort("/usr/bin/time -l reported no maximum resident set size")
    return {"wall_ms": wall, "peak_rss_bytes": int(rss.group(1)), "stdout": done.stdout}


def tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def hyperfine(commands, cwd, env, out: Path) -> None:
    run(["hyperfine", "--warmup", "3", "--runs", "10", "--style", "none",
         "--export-json", out, *commands], cwd=cwd, env=env, capture_output=True)


def control_rep(corpus: Path, home: Path, queries, rdir: Path, p) -> dict:
    shutil.copytree(models_dir(p["codesearch_home"]), models_dir(home))  # model only; no embedding cache
    before = file_set(models_dir(home))
    env = {"PATH": os.environ["PATH"], "HOME": str(home)}
    measure = timed([p["codesearch"], "-q", "index"], corpus, env)
    if file_set(models_dir(home)) != before:
        raise Abort("codesearch changed its model files during a trial (a download)")
    measure.pop("stdout")
    meta = json.loads((corpus / ".codesearch.db" / "metadata.json").read_text())
    if meta.get("model_short_name") != CODESEARCH_MODEL or meta.get("partial"):
        raise Abort(f"codesearch indexed with {meta.get('model_short_name')} (partial={meta.get('partial')})")
    measure["index_chunks"] = meta.get("total_chunks")
    measure["index_disk_bytes"] = tree_bytes(corpus / ".codesearch.db")
    measure["embedding_cache_bytes"] = tree_bytes(home / ".codesearch" / "embedding_cache")
    measure["corpus_root"] = str(corpus)
    args = config("control")["search_args"]
    with open(rdir / "results.jsonl", "w") as out:
        for q in queries:
            done = subprocess.run([str(p["codesearch"]), "-q", "search", *args, q["text"]],
                                  cwd=corpus, env=env, capture_output=True, text=True)
            out.write(json.dumps({"id": q["id"], "exit": done.returncode,
                                  "stdout": done.stdout, "stderr": done.stderr[-2000:]}) + "\n")
    hyperfine([shlex.join([str(p["codesearch"]), "-q", "search", *args, q["text"]])
               for q in queries[:LATENCY_QUERIES]], corpus, env, rdir / "latency.json")
    return measure


def build_index(python, corpus: Path, out: Path, revision: str, env, p) -> dict:
    defs = out.with_suffix(".defs.jsonl")
    with open(defs, "w") as f:
        start = time.monotonic()
        extract = subprocess.run(["/usr/bin/time", "-l", str(p["defs"]), str(corpus)], stdout=f,
                                 stderr=subprocess.PIPE, text=True, env=env)
        defs_ms = round((time.monotonic() - start) * 1000)
    if extract.returncode != 0:
        raise Abort(f"defs exited {extract.returncode}: {extract.stderr[-2000:]}")
    defs_rss = int(re.search(r"(\d+)\s+maximum resident set size", extract.stderr).group(1))
    measure = timed([python, PRODUCE, "index", corpus, defs, out, "--extension", p["vec0"],
                     "--revision", revision], out.parent, env)
    return {"wall_ms": defs_ms + measure["wall_ms"],
            "peak_rss_bytes": max(defs_rss, measure["peak_rss_bytes"]),
            "producer": json.loads(measure["stdout"])}


def treatment_rep(python, corpus: Path, home: Path, queries, rdir: Path, work: Path, p) -> dict:
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "HF_HOME": str(p["hf_home"]),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    measure = build_index(python, corpus, work / "index", "zod@5ff9566-stripped", env, p)
    cfg = work / "index" / "config.json"
    measure["index_disk_bytes"] = tree_bytes(work / "index" / "index.db")
    query_file = work / "queries.jsonl"
    query_file.write_text("".join(json.dumps(q) + "\n" for q in queries))
    done = subprocess.run([python, str(PRODUCE), "search", str(cfg), str(p["search_lab"]),
                           "--queries", str(query_file)], env=env, capture_output=True, text=True)
    (rdir / "results.jsonl").write_text(done.stdout)
    if done.returncode != 0:
        raise Abort(f"treatment search exited {done.returncode}: {done.stderr[-2000:]}")
    hyperfine([shlex.join([python, str(PRODUCE), "search", str(cfg), str(p["search_lab"]), q["text"]])
               for q in queries[:LATENCY_QUERIES]], work, env, rdir / "latency.json")
    measure["stale"] = stale_check(python, corpus, work, done.stdout, env, p)
    return measure


def stale_check(python, corpus: Path, work: Path, results: str, env, p) -> dict:
    """Edit the file of the first query's first hit, re-index, fetch the old span."""
    span = json.loads(results.splitlines()[0])["result"]["rows"][0]["span"]
    edited = work / "edited"
    shutil.copytree(corpus, edited)
    with open(edited / span["path"], "a") as f:
        f.write("\n// edited for the stale-citation check\n")
    build_index(python, edited, work / "index-edited", "zod@5ff9566-stripped-edit1", env, p)
    request = json.dumps({"op": "fetch", "corpus": "zod", "args": {"spans": [span]}}) + "\n"

    def fetch(index):
        done = subprocess.run([str(p["search_lab"]), "--config", str(work / index / "config.json"), "cli"],
                              input=request, capture_output=True, text=True, env=env)
        return json.loads(done.stdout)

    before, after = fetch("index"), fetch("index-edited")
    return {"path": span["path"], "original_returned": bool(before.get("rows")),
            "stale_rejected": after.get("error", {}).get("code") == "stale_span",
            "stale_returned_bytes": bool(after.get("rows"))}


def trial(variant: str) -> int:
    identities_path = CACHE / "identities.json"
    if not identities_path.exists():
        sys.exit("run `python3 run_prototype.py setup` first")
    identities = json.loads(identities_path.read_text())
    p = paths()
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS / f"{stamp}-{variant}"
    run_dir.mkdir(parents=True)  # never overwrite a run

    def event(kind, **fields):
        with open(run_dir / "events.jsonl", "a") as f:
            f.write(json.dumps({"at": datetime.datetime.now(datetime.UTC).isoformat(),
                                "event": kind, **fields}) + "\n")

    shutil.copy2(SPEC / "manifest.json", run_dir / "manifest.resolved.json")
    shutil.copy2(identities_path, run_dir / "identities.json")
    # Canonical path: codesearch reports symlink-resolved paths (macOS /var ->
    # /private/var), and the evaluator rejects results outside corpus_root.
    tmp = Path(tempfile.mkdtemp(prefix=f"{ID}-")).resolve()
    event("start", variant=variant, owned_temp_dir=str(tmp))
    outcome, reason = "error", ""
    try:
        want_cs = config("control")["binary_sha256"]
        if sha256(p["codesearch"]) != want_cs:
            raise Abort(f"codesearch binary is {sha256(p['codesearch'])}, manifest pins {want_cs}")
        for name in ("vec0", "search_lab", "defs"):
            if sha256(p[name]) != identities[name]:
                raise Abort(f"{name} changed since setup")
        gen_python = script_python(GENERATE, offline=True)
        python = script_python(PRODUCE, offline=True)
        gen = tmp / "gen"
        run([gen_python, GENERATE, p["zod"], gen], capture_output=True)
        digest = output(["go", "run", "./cmd/experimentctl", "digest", ID, gen], cwd=ROOT)
        event("fixture_digest", digest=digest)
        if digest != MANIFEST["source"]["content_digest"]:
            raise Abort(f"generated fixture digest {digest} != manifest {MANIFEST['source']['content_digest']}")
        for name in ("queries.jsonl", "gold.jsonl"):
            shutil.copy2(gen / name, run_dir / name)
        queries = [json.loads(line) for line in (gen / "queries.jsonl").read_text().splitlines()]
        for rep in range(1, MANIFEST["repetitions"] + 1):
            rdir, work = run_dir / f"rep{rep}", tmp / f"rep{rep}"
            rdir.mkdir()
            work.mkdir()
            corpus, home = work / "corpus", work / "home"
            shutil.copytree(gen / "corpus", corpus)
            home.mkdir()
            event("rep_start", rep=rep)
            if variant == "control":
                measure = control_rep(corpus, home, queries, rdir, p)
            else:
                measure = treatment_rep(python, corpus, home, queries, rdir, work, p)
            (rdir / "measure.json").write_text(json.dumps(measure, indent=2) + "\n")
            event("rep_end", rep=rep)
        outcome = "complete"
    except Abort as e:
        outcome, reason = "aborted", str(e)
    except KeyboardInterrupt:
        outcome, reason = "interrupted", "KeyboardInterrupt"
    except Exception as e:  # noqa: BLE001 - recorded, then re-raised below
        reason = f"{type(e).__name__}: {e}"
        raise
    finally:
        retained = outcome != "complete"
        if not retained and tmp.parent == Path(tempfile.gettempdir()) and tmp.name.startswith(f"{ID}-"):
            shutil.rmtree(tmp)
        event("cleanup", removed=None if retained else str(tmp), retained=str(tmp) if retained else None)
        (run_dir / "terminal.json").write_text(json.dumps(
            {"outcome": outcome, "reason": reason, "variant": variant,
             "retained_temp_dir": str(tmp) if retained else None}, indent=2) + "\n")
        print(f"{run_dir}: {outcome} {reason}".rstrip())
    return 0 if outcome == "complete" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    elif sys.argv[1:] in (["control"], ["treatment"]):
        sys.exit(trial(sys.argv[1]))
    else:
        sys.exit(__doc__)

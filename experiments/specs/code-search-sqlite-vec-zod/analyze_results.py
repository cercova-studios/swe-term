"""Evaluator for code-search-sqlite-vec-zod. Standard library only.

Usage: python3 analyze_results.py <control-run-dir> <treatment-run-dir>

A hit is a returned result in the gold file whose inclusive line range
overlaps the gold inclusive line range. Per variant and repetition it computes
recall@10, recall@1 and MRR@10, then reports medians across repetitions,
paired per-query discordance (repetition 1), index and latency medians, and the
hard-failure counters, which are never averaged: query errors, rankings that
change between repetitions, stale spans that return bytes, and a missing or
incomplete terminal record. Prints one JSON object with the manifest verdict:
accept, reject, inconclusive or abort.

Line conventions: codesearch reports start_line 0-based and end_line exclusive
(src/chunker/mod.rs and semantic.rs at d0ec3047), so its inclusive 1-based
range is (start_line + 1, end_line). search-lab spans are 1-based inclusive.
"""
import json
import statistics
import sys
from pathlib import Path

K = 10
MIN_QUERIES = 50
RECALL_MARGIN = 0.05


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def control_results(record, corpus_root: str):
    """Return (results, error) for one codesearch query record."""
    if record["exit"] != 0:
        return None, f"exit {record['exit']}: {record['stderr'][-200:]}"
    try:
        hits = json.loads(record["stdout"])["results"]
    except (ValueError, KeyError) as e:
        return None, f"unparseable output: {e}"
    prefix = corpus_root.rstrip("/") + "/"
    out = []
    for h in hits[:K]:
        if not h["path"].startswith(prefix):
            return None, f"result outside the corpus: {h['path']}"
        out.append((h["path"][len(prefix):], h["start_line"] + 1, h["end_line"]))
    return out, None


def treatment_results(record):
    result = record["result"]
    if result.get("ok") is False or "rows" not in result:
        return None, json.dumps(result.get("error", result))[:200]
    return [(r["span"]["path"], r["span"]["line_start"], r["span"]["line_end"])
            for r in result["rows"][:K]], None


def rank(results, gold):
    for i, (path, start, end) in enumerate(results, start=1):
        if path == gold["file"] and start <= gold["line_end"] and gold["line_start"] <= end:
            return i
    return None


def wall_ms(measurement):
    """One hyperfine 2.0 sample (export schema with `measurements`) in ms."""
    clock = measurement["time_wall_clock"]
    if clock["unit"] != "second":
        sys.exit(f"unexpected hyperfine time unit {clock['unit']!r}")
    return clock["value"] * 1000


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def variant(run_dir: Path, name: str, gold):
    failures = []
    terminal = run_dir / "terminal.json"
    if not terminal.exists():
        failures.append("missing terminal record")
    elif json.loads(terminal.read_text())["outcome"] != "complete":
        failures.append(f"terminal outcome {json.loads(terminal.read_text())['outcome']}")
    reps = sorted(run_dir.glob("rep*"), key=lambda p: int(p.name[3:]))
    per_rep, rankings, measures = [], [], []
    for rep in reps:
        measure = json.loads((rep / "measure.json").read_text())
        measures.append(measure)
        ranks, results_by_query = {}, {}
        for record in load_jsonl(rep / "results.jsonl"):
            if name == "control":
                results, error = control_results(record, measure["corpus_root"])
            else:
                results, error = treatment_results(record)
            if error:
                failures.append(f"{rep.name} {record['id']}: query error {error}")
                continue
            results_by_query[record["id"]] = results
            ranks[record["id"]] = rank(results, gold[record["id"]])
        missing = set(gold) - set(ranks)
        if missing:
            failures.append(f"{rep.name}: no result for {len(missing)} queries")
        n = len(gold)
        per_rep.append({
            "recall_at_10": sum(r is not None for r in ranks.values()) / n,
            "recall_at_1": sum(r == 1 for r in ranks.values()) / n,
            "mrr_at_10": sum(1 / r for r in ranks.values() if r) / n,
            "ranks": ranks,
        })
        rankings.append(results_by_query)
        if name == "treatment" and measure["stale"]["stale_returned_bytes"]:
            failures.append(f"{rep.name}: stale span returned bytes")
    changed = sorted(q for q in gold if len({json.dumps(r.get(q)) for r in rankings}) > 1)
    failures += [f"ranking changed across repetitions: {q}" for q in changed]
    latency = []
    for rep in reps:
        samples = [wall_ms(m) for result in json.loads((rep / "latency.json").read_text())["results"]
                   for m in result["measurements"]]
        latency.append((percentile(samples, 50), percentile(samples, 95)))
    summary = {
        "repetitions": len(reps),
        **{m: statistics.median(r[m] for r in per_rep)
           for m in ("recall_at_10", "recall_at_1", "mrr_at_10")},
        "index_wall_time_ms": statistics.median(m["wall_ms"] for m in measures),
        "index_peak_rss_bytes": statistics.median(m["peak_rss_bytes"] for m in measures),
        "index_disk_bytes": statistics.median(m["index_disk_bytes"] for m in measures),
        "query_latency_p50_ms": statistics.median(p50 for p50, _ in latency),
        "query_latency_p95_ms": statistics.median(p95 for _, p95 in latency),
    }
    if name == "treatment":
        summary["stale_citation_rejected"] = all(m["stale"]["stale_rejected"] for m in measures)
    return summary, per_rep, failures


def main(control_dir: Path, treatment_dir: Path):
    for name in ("queries.jsonl", "gold.jsonl"):
        if (control_dir / name).read_bytes() != (treatment_dir / name).read_bytes():
            sys.exit(f"{name} differs between runs; they did not use the same fixture")
    gold = {g["id"]: g for g in load_jsonl(control_dir / "gold.jsonl")}
    control, control_reps, control_failures = variant(control_dir, "control", gold)
    treatment, treatment_reps, treatment_failures = variant(treatment_dir, "treatment", gold)
    c_hits = {q for q, r in control_reps[0]["ranks"].items() if r} if control_reps else set()
    t_hits = {q for q, r in treatment_reps[0]["ranks"].items() if r} if treatment_reps else set()
    failures = [f"control: {f}" for f in control_failures] + [f"treatment: {f}" for f in treatment_failures]
    if len(gold) < MIN_QUERIES:
        failures.append(f"only {len(gold)} queries; at least {MIN_QUERIES} required")
    if failures or not control_reps or not treatment_reps:
        verdict = "abort"
    elif treatment["recall_at_10"] < control["recall_at_10"] - RECALL_MARGIN:
        verdict = "reject"
    elif (treatment["query_latency_p95_ms"] <= 2 * control["query_latency_p95_ms"]
          and treatment["index_peak_rss_bytes"] <= control["index_peak_rss_bytes"]):
        verdict = "accept"
    else:
        verdict = "inconclusive"
    print(json.dumps({
        "verdict": verdict,
        "queries": len(gold),
        "control": control,
        "treatment": treatment,
        "discordant": {"control_only": sorted(c_hits - t_hits), "treatment_only": sorted(t_hits - c_hits)},
        "hard_failures": failures,
        "runs": {"control": str(control_dir), "treatment": str(treatment_dir)},
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))

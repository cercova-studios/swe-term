# Frozen fixtures

This experiment uses a `generated` source. The fixture tree is the output of
`generate.py`, not hand-written files.

## Files

| File | Role |
|---|---|
| `generate.py` (+ `.lock`) | Builds the stripped zod corpus, `queries.jsonl` and `gold.jsonl` from zod `5ff9566` with seed `20261128`: `uv run --locked --script generate.py <zod>/packages/zod/src <out-dir>` |
| `produce_index.py` (+ `.lock`) | Treatment index producer and query client: CPG definition-span chunks, MiniLM embeddings, search-lab tables including `source_spans` |
| `../run_prototype.py` | `setup` (network, once), then `control` or `treatment` (offline, 3 repetitions, fresh `HOME` each) |
| `../analyze_results.py` | Evaluator. Applies the rubric and acceptance rule in `manifest.json` |

## Generated outputs (frozen by digest)

- `corpus/`: `packages/zod/src`, with each selected JSDoc block blanked line
  for line so gold line ranges stay valid.
- `queries.jsonl`: one `{"id", "text"}` per line, in sampled order.
- `gold.jsonl`: one `{"id", "file", "line_start", "line_end"}` per line.

Record `just experiment-digest code-search-sqlite-vec-zod <out-dir>` in
`manifest.json` `source.content_digest`; the runner checks it before every run. Do not regenerate after inspecting
results. A different corpus or query rule needs a new experiment ID.

zod is MIT-licensed, so a stripped copy can be redistributed. Never include
credentials, proprietary data or personal data.

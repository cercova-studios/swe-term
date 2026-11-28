# Frozen fixtures

This experiment uses a `generated` source. The fixture tree is the output of
`generate.py`, not hand-written files.

## To write before the ready gate

| File | Role | Status |
|---|---|---|
| `generate.py` | Builds the stripped zod corpus, `queries.jsonl` and `gold.jsonl` from zod `5ff9566` with seed `20261128`. Run `uv run generate.py <zod>/packages/zod/src <out-dir>` | written |
| `produce_index.py` | Treatment index producer: CPG definition-span chunks, MiniLM embeddings, search-lab tables including `source_spans` | not written |
| `run_prototype.sh` | Runs one variant into a fresh temporary directory with `HOME` isolated | not written |
| `analyze_results.py` | Evaluator. Applies the rubric in `manifest.json` | not written |

## Generated outputs (frozen by digest)

- `corpus/`: `packages/zod/src`, with each selected JSDoc block blanked line
  for line so gold line ranges stay valid.
- `queries.jsonl`: one `{"id", "text"}` per line, in sampled order.
- `gold.jsonl`: one `{"id", "file", "line_start", "line_end"}` per line.

Record the output tree's `just experiment-digest` value in
`manifest.json` `source.content_digest`. Do not regenerate after inspecting
results. A different corpus or query rule needs a new experiment ID.

zod is MIT-licensed, so a stripped copy can be redistributed. Never include
credentials, proprietary data or personal data.

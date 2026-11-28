# Frozen fixtures

Place only reviewed, redistributable experiment inputs here.

- Keep fixtures minimal and deterministic.
- This README is itself a fixture file. Rewording it changes
  `source.content_digest` and fails `experiment-ready` until the manifest
  digest is re-recorded.
- Record their aggregate content digest in `manifest.json` before preregistration.
- Never include credentials, proprietary workplace data, or personal data.
- Do not alter fixtures after inspecting results. Create a new experiment ID or
  revision when the corpus changes.

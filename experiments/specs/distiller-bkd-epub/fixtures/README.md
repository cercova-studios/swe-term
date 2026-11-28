# Frozen fixtures

The four article pages in `selection.json` are third-party web pages. The
repository does not redistribute them. `selection.json` records each URL and
the SHA-256 of the bytes captured at selection time (seed `20261012`).

To re-acquire them into a scratch directory:

```sh
python3 fetch.py <out-dir>
```

It reports `match` or `DRIFT` per page and exits non-zero on any drift. Live
pages change, so before preregistration pin the accepted bytes, for example as
dated archive snapshots, and record their digest in `manifest.json`.

- Never include credentials, proprietary workplace data, or personal data.
- Do not alter fixtures after inspecting results. Create a new experiment ID or
  revision when the corpus changes.

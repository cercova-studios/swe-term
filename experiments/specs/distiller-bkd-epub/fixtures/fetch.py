"""Re-acquire the distiller-bkd-epub fixture pages (stdlib only).

Usage: python3 fetch.py <out-dir>

The repository does not redistribute these third-party pages. This script
downloads each selected URL from selection.json into <out-dir>/<fixture> and
compares its SHA-256 with the bytes captured at selection time. Live pages
drift; a mismatch is reported, not hidden. Pin the accepted bytes (or a
dated archive snapshot) before preregistration.
"""
import hashlib, json, sys, urllib.request
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit(__doc__)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
selection = json.loads((Path(__file__).parent / "selection.json").read_text())["selection"]
drift = 0
for row in selection:
    if not row.get("fixture"):
        continue
    req = urllib.request.Request(row["url"], headers={"User-Agent": "swe-term-experiment-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
    (out / row["fixture"]).write_bytes(body)
    got = hashlib.sha256(body).hexdigest()
    same = got == row["sha256"]
    drift += not same
    print(f"{'match' if same else 'DRIFT'} {row['fixture']} {got} {row['url']}")
sys.exit(1 if drift else 0)

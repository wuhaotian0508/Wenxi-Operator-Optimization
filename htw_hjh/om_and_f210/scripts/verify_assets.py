"""Verify the 13 primary assets against the original release manifest."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
specs=json.loads((root/'config/model_manifest.json').read_text())['assets']
for name,spec in specs.items():
    p=root/'model'/spec['relative_path']
    if not p.is_file() or p.stat().st_size != spec['size_bytes']:
        raise SystemExit(f'Missing or wrong size: {name}')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    if h.hexdigest() != spec['sha256']: raise SystemExit(f'SHA256 mismatch: {name}')
    print(f'OK {name}',flush=True)
print(f'Passed: {len(specs)} assets')

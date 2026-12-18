"""Print read-only hashes for local production files and earlier research evidence."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATHS = ('datasets', 'ml_engine/saved_models', 'ml_engine/models/model_registry.json',
         'research/west_bengal/stage_3_1', 'research/west_bengal/stage_3_1_run2',
         'research/west_bengal/stage_3_2', 'research/west_bengal/stage_3_3',
         'research/west_bengal/stage_3_4', 'research/west_bengal/stage_3_5',
         'research/west_bengal/stage_3_6', 'backend/db.sqlite3',
         'backend/db.sqlite3-wal', 'backend/db.sqlite3-shm')


def inventory(root=ROOT):
    result = {}
    for name in PATHS:
        path = root / name
        if not path.exists():
            continue
        for f in ([path] if path.is_file() else path.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                h = hashlib.sha256()
                with f.open('rb') as src:
                    for block in iter(lambda: src.read(1024 * 1024), b''):
                        h.update(block)
                result[str(f.relative_to(root))] = h.hexdigest()
    return result


if __name__ == '__main__':
    print(json.dumps(inventory(), sort_keys=True, indent=2))

"""Decompress the included datasets and verify their SHA-256 hashes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['A', 'B', 'both'], default='both')
    options = parser.parse_args()
    manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf-8'))
    labels = ['A', 'B'] if options.dataset == 'both' else [options.dataset]
    for label in labels:
        folder = (ROOT / 'data' / label).resolve()
        for record in manifest['datasets'][label]['files']:
            target = (folder / record['file']).resolve()
            target.relative_to(folder)
            if target.exists():
                if sha256(target) != record['sha256']:
                    raise ValueError('Existing file has a different checksum: ' + str(target))
                print('Verified ' + str(target.relative_to(ROOT)), flush=True)
                continue
            compressed = target.with_suffix(target.suffix + '.gz')
            if not compressed.is_file():
                raise FileNotFoundError(compressed)
            temporary = None
            try:
                value = hashlib.sha256()
                with tempfile.NamedTemporaryFile(dir=str(folder), prefix='.extract-', delete=False) as output:
                    temporary = Path(output.name)
                    with gzip.open(compressed, 'rb') as source:
                        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
                            output.write(block)
                            value.update(block)
                if value.hexdigest() != record['sha256']:
                    raise ValueError('Decompressed checksum mismatch: ' + str(compressed))
                temporary.replace(target)
                temporary = None
                print('Prepared ' + str(target.relative_to(ROOT)), flush=True)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()


if __name__ == '__main__':
    main()

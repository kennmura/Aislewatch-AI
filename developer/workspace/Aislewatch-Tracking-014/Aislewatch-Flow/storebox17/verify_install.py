"""Compare an unpacked engineering tree to an independently held manifest digest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root,expected):
    root=root.resolve()
    path=root/'MANIFEST.json'
    if not expected or sha(path)!=expected:raise ValueError('Manifest mismatch')
    entries=json.loads(path.read_bytes())['files']
    for name,digest in entries.items():
        p=root/name
        if not p.resolve().is_relative_to(root) or p.resolve()!=p or not p.is_file() or sha(p)!=digest:
            raise ValueError('Reinstall from a clean copy. Missing or changed file '+name)
    for p in root.rglob('*'):
        rel=p.relative_to(root)
        if rel.parts[0]=='.venv' or '__pycache__' in rel.parts:continue
        if p.is_symlink() or (p.is_file() and p!=path and rel.as_posix() not in entries):
            raise ValueError('Unexpected file in product tree')
    return len(entries)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected_digest')
    try:print(verify(Path(__file__).parent,parser.parse_args().expected_digest),'files verified. No release approval.')
    except (ValueError,KeyError,OSError) as exc:sys.exit(str(exc))

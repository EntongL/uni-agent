#!/usr/bin/env python3
"""Capture the validated local environment, including editable source installs."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tarfile

ROOT = Path(__file__).resolve().parents[3]
APP = Path('/home/work/user-job-dir/app')
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--models', nargs='+', default=['Qwen3.5-0.8B', 'Qwen3.5-4B'])
parser.add_argument('--check-only', action='store_true')
parser.add_argument('--cann-from-base', action='store_true', help='Require matching CANN/NNAL in BASE_IMAGE instead of copying them')
args = parser.parse_args()
if sys.version_info[:2] != (3, 12):
    parser.error('Run using the validated Python 3.12 venv')
paths = {
    APP / 'lib/py/venv', Path(sys.base_prefix), ROOT,
    Path('/usr/local/Ascend/ascend-toolkit'), Path('/usr/local/Ascend/cann'),
    Path('/usr/local/Ascend/cann-9.1.0'), Path('/usr/local/Ascend/nnal'),
}
if args.cann_from_base:
    paths = {p for p in paths if not str(p).startswith('/usr/local/Ascend/')}
site = Path(sysconfig.get_paths()['purelib'])
for finder in site.glob('__editable__*finder.py'):
    tree = ast.parse(finder.read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', '') == 'MAPPING':
            for value in ast.literal_eval(node.value).values():
                source = Path(value)
                # Capture full projects, including non-package resources.
                if '/third_party/' in value:
                    source = APP / 'lib/py/third_party' / value.split('/third_party/')[1].split('/')[0]
                elif '/vllm-ascend-' in value:
                    source = source.parent
                paths.add(source)
for name in args.models:
    paths.add(APP / 'model' / name)
paths.add(args.data.resolve())
# Follow directory aliases so the archive contains their targets, too.
for path in list(paths):
    paths.add(path.resolve())
for path in paths:
    if not path.exists():
        raise SystemExit(f'Missing dependency: {path}')
selected = [p for p in sorted(paths) if not any(q != p and q in p.parents for q in paths)]
print(json.dumps([str(p) for p in selected], indent=2))
if args.check_only:
    raise SystemExit(0)
args.output.mkdir(parents=True, exist_ok=True)
if args.output.resolve().is_relative_to(ROOT) and not args.output.resolve().is_relative_to(ROOT / 'runtime'):
    raise SystemExit('Output must be outside the repository or under runtime/ (avoid recursive archive)')

def filter_entry(info):
    parts = Path(info.name).parts
    if any(p in {'.git', '__pycache__', '.ssh', '.aws', '.codex', '.agents'} for p in parts):
        return None
    if any(p == '.env' or p.startswith('.env.') for p in parts):
        return None
    if str(ROOT).lstrip('/') in info.name and any(p in {'runtime', '.venv'} for p in parts):
        return None
    return info

with tarfile.open(args.output / 'environment.tar.partial', 'w') as archive:
    for path in selected:
        archive.add(path, arcname=str(path).lstrip('/'), filter=filter_entry)
    # Scripts and data retain original paths. Docker's default home alias is
    # recreated as a directory link, not assumed to exist on the target.
    alias = tarfile.TarInfo('home/naie/work')
    alias.type = tarfile.SYMTYPE
    alias.linkname = str(APP)
    archive.addfile(alias)
    archive.add(args.data.resolve(), arcname='opt/ascend-triton/train.parquet')
(args.output / 'environment.tar.partial').replace(args.output / 'environment.tar')
(args.output / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
(args.output / 'manifest.json').write_text(json.dumps({'cann_from_base': args.cann_from_base, 'python': sys.version, 'machine': os.uname().machine, 'paths': [str(p) for p in selected]}, indent=2))
print('Snapshot written:', args.output)

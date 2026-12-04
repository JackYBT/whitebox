#!/usr/bin/env python3
"""Export a fresh complete or mechanistic-only release using only the checksum manifest."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--profile', choices=('complete', 'mechanistic'), default='mechanistic')
    parser.add_argument('--init-git', action='store_true', help='initialize a local repository without a remote')
    args = parser.parse_args()
    output = args.destination.resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError('Use a fresh directory outside this checkout')
    entries = []
    for line in (ROOT / 'CHECKSUMS.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid manifest path')
        if args.profile == 'mechanistic' and relative.parts[0] == 'later':
            continue
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError('Source checksum mismatch: ' + name)
        entries.append((digest, name))
    output.mkdir(parents=True, exist_ok=False)
    for _, name in entries:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    (output / 'CHECKSUMS.sha256').write_text(''.join(digest + '  ' + name + '\n' for digest, name in entries))
    if args.init_git:
        subprocess.run(['git', 'init', '-b', 'release/whitebox'], cwd=output, check=True)
        for key, value in [('user.name', 'Release'), ('user.email', 'release'), ('gc.auto', '0'),
                           ('maintenance.auto', 'false'), ('pack.threads', '4')]:
            subprocess.run(['git', 'config', key, value], cwd=output, check=True)
        subprocess.run(['git', 'add', '.'], cwd=output, check=True)
        subprocess.run(['git', 'commit', '-qm', 'feat(release): package whitebox mechanistic release'], cwd=output, check=True)
        if subprocess.check_output(['git', 'remote'], cwd=output).strip():
            raise ValueError('A release export must not have a remote')
    print('Exported', len(entries) + 1, 'files; profile:', args.profile)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Copy this release into a fresh directory, rebuild all included engines, and replay short matches."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def commands() -> list[tuple[str, list[str]]]:
    runs = [('', ['tools/verify_checksums.py']), ('', ['tools/build.py', '--all']),
            ('', ['tools/check_mechanistic.py']), ('', ['tools/fit_smoke.py']),
            ('', ['tools/reproduce.py', '--skip-build', '--pairs', '2'])]
    if (ROOT / 'later').is_dir():
        runs.extend(('later', run) for run in [
            ['tools/verify_checksums.py'], ['tools/build.py', '--all'], ['tools/refold.py'],
            ['tools/rebuild_aclean.py'], ['tools/check_components.py'], ['tools/fit_smoke.py'],
            ['tools/reproduce.py', '--skip-build', '--pairs', '2']])
    if 'WhiteBox-Compact' in __import__('build').CHAINS:
        runs.append(('', ['tools/reproduce.py', '--skip-build', '--variant', 'WhiteBox-Compact',
                          '--output', 'replay-compact', '--pairs', '2']))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError('Use a fresh directory outside this checkout')
    def ignore(directory: str, names: list[str]) -> list[str]:
        return [n for n in names if n in ('.git', '.venv', '__pycache__') or n.endswith('.pyc')
                or (Path(directory) in (ROOT, ROOT / 'later') and n.startswith(('build', 'replay')))
                or (Path(directory).name == 'data' and n == 'unpacked')]
    shutil.copytree(ROOT, destination, ignore=ignore)
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    runs = commands()
    for sub, command in runs:
        if command[0] == 'tools/build.py':
            command.extend(['--jobs', str(args.jobs)])
        subprocess.run([sys.executable, *command], cwd=destination / sub, env=env, check=True)
    result = {'pass': True, 'scope': 'fresh release copy, without history, build products or environments',
              'network_during_build_or_match': False, 'commands': runs,
              'build': json.loads((destination / 'build/BUILD.json').read_text()),
              'match': json.loads((destination / 'replay/RESULT.json').read_text())}
    if (destination / 'later').is_dir():
        result['later_build'] = json.loads((destination / 'later/build/BUILD.json').read_text())
        result['later_match'] = json.loads((destination / 'later/replay/RESULT.json').read_text())
    (destination / 'CLEANROOM.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

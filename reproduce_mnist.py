#!/usr/bin/env python3
"""Rerun all checkpoint/MNIST studies and compare fresh outputs with the paper."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from artifact_utils import ROOT, ReleaseError, sha256, verify_artifact
from mnist_verification import verify_results


def prepare_workspace(source: Path, destination: Path) -> Path:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Choose a new output directory; this one already exists: {destination}')
    if destination.resolve().is_relative_to(source.resolve()):
        raise ReleaseError('The replay output cannot be inside the frozen artifact')
    destination.mkdir(parents=True, exist_ok=False)
    work = destination / 'work'
    work.mkdir()
    for script in source.glob('*.py'):
        shutil.copyfile(script, work / script.name)
    (work / 'artifacts').mkdir()
    (work / 'figs').mkdir()
    (destination / 'logs').mkdir()
    return work


def save_report(path, report):
    staged = path.with_suffix('.json.tmp')
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    staged.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mnist-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'replay/mnist')
    parser.add_argument('--threads', type=int, default=24,
                        help='CPU threads; the published run used 24')
    parser.add_argument('--download-mnist', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')

    report_path = None
    report = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(), 'steps': []}
    try:
        verify_artifact(require_data=True)
        reference = ROOT / 'artifact/artifacts'
        checkpoint = args.checkpoint.expanduser().resolve()
        expected = json.loads((reference / 'mondeq_mnist10k.json').read_text())['checkpoint_sha256']
        if sha256(checkpoint) != expected:
            raise ReleaseError('Checkpoint differs from the one used in the paper')
        versions = {name: importlib.metadata.version(name) for name in
                    ['numpy', 'torch', 'torchvision', 'matplotlib', 'mpmath', 'scipy', 'sympy']}
        destination = args.output.expanduser().absolute()
        work = prepare_workspace(ROOT / 'artifact', destination)
        report_path = destination / 'report.json'
        env = os.environ.copy()
        overrides = {'OMP_NUM_THREADS': str(args.threads), 'MKL_NUM_THREADS': str(args.threads),
                     'OPENBLAS_NUM_THREADS': '1', 'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1'}
        env.update(overrides)
        data = str(args.mnist_root.expanduser().resolve())
        shared = ['--checkpoint', str(checkpoint), '--data', data]
        primary = ['--checkpoint', str(checkpoint), '--mnist-root', data,
                   '--n', '10000', '--n-calibration', '10000', '--calibration-start', '50000',
                   '--batch-size', '512', '--budget', '60', '--horizon', '300',
                   '--timing-warmups', '2', '--timing-repeats', '10']
        if args.download_mnist:
            primary.append('--download-mnist')
        steps = [
            ('reproduce_mondeq_mnist.py', primary),
            ('measure_decision_angle.py', shared + ['--images', '10000', '--iterations', '300']),
            ('measure_window_certification.py', shared + ['--images', '10000', '--traces',
                 str(reference / 'mondeq_mnist10k_traces.npz')]),
            ('measure_full_pair_rule.py', shared + ['--images', '10000', '--horizon', '300',
                 '--batch-size', '512', '--budget', '60', '--timing-warmups', '2', '--timing-repeats', '10']),
            ('measure_cached_endpoint.py', shared + ['--images', '10000', '--horizon', '300',
                 '--batch-size', '512', '--budget', '60', '--warmups', '2', '--repeats', '10',
                 '--threads', str(args.threads)]),
            ('crosscheck_spectral_high_precision.py', []),
            ('make_mondeq_figure.py', []),
        ]
        report.update({'python': sys.version, 'packages': versions, 'environment_overrides': overrides,
                       'checkpoint_sha256': expected,
                       'source_manifest_sha256': sha256(ROOT / 'artifact/release_manifest.json'),
                       'scope': 'All seven checkpoint/MNIST programs; no training or theoretical searches'})
        save_report(report_path, report)
        for index, (script, arguments) in enumerate(steps, 1):
            command = [sys.executable, str(work / script), *arguments]
            log_path = destination / 'logs' / f'{index:02d}-{Path(script).stem}.log'
            step = {'program': script, 'command': command, 'status': 'running',
                    'log': str(log_path.relative_to(destination))}
            report['steps'].append(step)
            save_report(report_path, report)
            print(f'[{index}/{len(steps)}] {script} — log: {log_path}', flush=True)
            started = time.monotonic()
            with log_path.open('wb') as log:
                completed = subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
            step.update({'seconds': round(time.monotonic() - started, 3),
                         'exit_code': completed.returncode,
                         'status': 'passed' if completed.returncode == 0 else 'failed'})
            save_report(report_path, report)
            if completed.returncode:
                raise ReleaseError(f'{script} exited with {completed.returncode}; see {log_path}')
        report['verification'] = verify_results(reference, work / 'artifacts')
        verify_artifact(require_data=True)
        report['status'] = 'passed'
        report['completed_at'] = datetime.now(timezone.utc).isoformat()
        save_report(report_path, report)
        print(f'All MNIST studies and numerical comparisons passed. Report: {report_path}')
        print('New timings are recorded and checked internally; published seconds are not pass/fail targets.')
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if report_path is not None:
            report.update({'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                           'completed_at': datetime.now(timezone.utc).isoformat()})
            save_report(report_path, report)
        print(f'MNIST reproduction failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

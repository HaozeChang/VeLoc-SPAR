"""Evaluate eight sequences at seven sampling step counts, optionally after training."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = [
    ('nclt', '2012-02-12'),
    ('nclt', '2012-02-19'),
    ('nclt', '2012-03-31'),
    ('nclt', '2012-05-26'),
    ('oxford', '2019-01-15-13-06-37'),
    ('oxford', '2019-01-17-13-26-39'),
    ('oxford', '2019-01-17-14-03-00'),
    ('oxford', '2019-01-18-14-14-42'),
]
STEPS = [1, 2, 4, 8, 10, 15, 20]


def process_identity(pid):
    try:
        # Field 22 is process start time; command names can contain spaces.
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return None


def gpu_memory(gpu):
    output = subprocess.check_output([
        'nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used',
        '--format=csv,noheader,nounits',
    ], text=True)
    return int(output.strip())


def wait_for_training(pids, gpu):
    identities = {pid: process_identity(pid) for pid in pids}
    print(f'Waiting for training PIDs {identities}; GPU {gpu}', flush=True)
    while any(identity is not None and process_identity(pid) == identity
              for pid, identity in identities.items()):
        print(f'Training active; GPU used {gpu_memory(gpu)} MiB', flush=True)
        time.sleep(30)
    print('Tracked training processes exited; waiting for GPU to remain below 4096 MiB.', flush=True)
    idle_samples = 0
    while idle_samples < 3:
        used = gpu_memory(gpu)
        idle_samples = idle_samples + 1 if used < 4096 else 0
        print(f'GPU used {used} MiB; idle checks {idle_samples}/3', flush=True)
        if idle_samples < 3:
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='results/veloc_sweep')
    parser.add_argument('--batch-size', type=int, default=28)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--wait-pid', type=int, nargs='+')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MPLBACKEND='Agg',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    if args.wait_pid and not args.dry_run:
        wait_for_training(args.wait_pid, args.gpu)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
    summary_path = output / 'summary.csv'
    fields = ['dataset', 'sequence', 'steps', 'status', 'mean_translation_m',
              'mean_rotation_deg', 'median_translation_m', 'median_rotation_deg', 'seconds']
    failures = 0
    for dataset, sequence in SEQUENCES:
        for steps in STEPS:
            run_dir = output / dataset / sequence / f'steps_{steps:02d}'
            command = [sys.executable, str(ROOT / 'scripts/test_veloc.py'),
                       '--config', f'cfgs/{dataset}.yaml',
                       f'eval_sequences=[{sequence}]', f'sampling_timesteps={steps}',
                       f'train.val_batch_size={args.batch_size}',
                       f'train.num_workers={args.num_workers}', f'exp_dir={run_dir}']
            if args.dry_run:
                print(' '.join(command))
                continue
            if (run_dir / 'completed').exists():
                print(f'SKIP completed: {run_dir}', flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f'START {dataset} {sequence} steps={steps}', flush=True)
            started = time.monotonic()
            with (run_dir / 'console.log').open('w') as console:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=console,
                                        stderr=subprocess.STDOUT)
            row = dict(dataset=dataset, sequence=sequence, steps=steps,
                       status='ok' if result.returncode == 0 else f'failed:{result.returncode}',
                       seconds=round(time.monotonic() - started, 2))
            if result.returncode == 0:
                log = (run_dir / 'log.txt').read_text()
                for column, label in [
                    ('mean_translation_m', 'Mean Position Error(m)'),
                    ('mean_rotation_deg', 'Mean Orientation Error(degrees)'),
                    ('median_translation_m', 'Median Position Error(m)'),
                    ('median_rotation_deg', 'Median Orientation Error(degrees)'),
                ]:
                    match = re.search(re.escape(label) + r':\s*(\S+)', log)
                    if not match:
                        raise RuntimeError(f'Missing {label} in {run_dir}/log.txt')
                    row[column] = float(match.group(1))
            else:
                failures += 1
            write_header = not summary_path.exists()
            with summary_path.open('a', newline='') as summary:
                writer = csv.DictWriter(summary, fieldnames=fields)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            if result.returncode == 0:
                (run_dir / 'completed').write_text('ok\n')
            print(f'END {dataset} {sequence} steps={steps}: {row}', flush=True)
            if result.returncode != 0:
                # A shared environment or GPU failure should not trigger 55 more failures.
                print(f'Stopping; inspect {run_dir}/console.log. Rerun to resume.', flush=True)
                break
        if failures:
            break
    if not args.dry_run:
        print(f'Sweep finished; failures={failures}; summary={summary_path}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

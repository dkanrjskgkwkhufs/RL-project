"""GIFs of saved runs at several training stages, to see why a run fails.
Each GIF is one deterministic episode on one fixed target (default 1.25,0.9).
Also writes summary.csv: termination reason, release time, steps, best-distance per run/stage.

Usage (from basketball-throwing-rl):
  python scripts/stage_gifs.py --level runs/curr/scale-0.2 --out runs/curr/gifs
Options: --runs NAME ... (default: failed runs + one successful reference)
         --steps 50000 250000 500000 final   --target 1.25,0.9
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).with_name('torque_experiment.py')
DEFAULT_RUNS = ['none-seed45', 'none-seed47', 'work-seed42', 'both-seed43', 'both-seed46',
                'both-seed47', 'torque-seed47', 'none-seed42']  # last one succeeded (reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--level', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    parser.add_argument('--steps', nargs='+', default=['50000', '250000', '500000', 'final'])
    parser.add_argument('--target', default='1.25,0.9')
    args = parser.parse_args()
    seed = json.loads((args.level / 'protocol.json').read_text())['evaluation_seed']
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / '_tmp'
    rows = []
    for name in args.runs:
        run = args.level / name
        for step in args.steps:
            label = f'{name}_{step}'
            work = tmp / label
            if work.exists():
                shutil.rmtree(work)
            command = [sys.executable, str(EXPERIMENT), 'evaluate', '--run', str(run),
                       '--out', str(work), '--seed', str(seed), '--targets', args.target, '--gif']
            if step != 'final':
                command += ['--checkpoint-steps', step]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(f'FAILED {label}: {result.stderr.strip().splitlines()[-1:]}', flush=True)
                continue
            gif = work / 'first_episode.gif'
            shutil.copy(gif, args.out / f'{label}.gif')
            ep = json.loads((work / 'evaluation.json').read_text())['episodes'][0]
            rows.append({'run': name, 'step': step, 'success': ep['is_success'],
                         'reason': ep['termination_reason'], 'release_time_s': ep['release_time_s'],
                         'elapsed_steps': ep['elapsed_steps'],
                         'return': round(ep['episode_return'], 2)})
            print(label, rows[-1]['reason'], flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    if rows:
        with (args.out / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'done: GIFs and summary.csv in {args.out}')


if __name__ == '__main__':
    main()

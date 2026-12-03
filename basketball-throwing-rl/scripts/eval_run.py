"""Evaluate one saved run on the study's fixed 300 targets.

Usage (from basketball-throwing-rl):
  python scripts/eval_run.py --run runs/jaebeom/none-seed42 --protocol runs/laptop/scale-1/protocol.json --out runs/eval_jaebeom_none42
Add --gif to also save the first episode as a GIF. Use --checkpoint-steps N for a saved checkpoint.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name('torque_experiment.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True,
                        help='Folder with config.json, final_model.zip, vecnormalize.pkl')
    parser.add_argument('--protocol', type=Path, required=True, help='protocol.json of the study')
    parser.add_argument('--out', type=Path, required=True, help='New output folder')
    parser.add_argument('--checkpoint-steps', type=int, default=None)
    parser.add_argument('--gif', action='store_true')
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    command = [sys.executable, str(SCRIPT), 'evaluate',
               '--run', str(args.run), '--out', str(args.out),
               '--seed', str(protocol['evaluation_seed']),
               '--targets', *[f'{x},{z}' for x, z in protocol['targets_xz']]]
    if args.checkpoint_steps is not None:
        command += ['--checkpoint-steps', str(args.checkpoint_steps)]
    if args.gif:
        command.append('--gif')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
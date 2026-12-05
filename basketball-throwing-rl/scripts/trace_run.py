"""Joint/action/ball trace of saved runs, to see how failing and successful policies move.
One deterministic episode per run on one fixed target. Prints a compact table and writes a CSV
per run (every control step) next to --out.

Usage (from basketball-throwing-rl):
  python scripts/trace_run.py --level runs/touch/scale-0.2 --out runs/touch/traces \
      --runs none-seed43 none-seed47 none-seed42 none-seed46
Options: --checkpoint-steps N (default: final)  --target 1.25,0.9  --seed 27000
Columns: q1 = shoulder angle, q2 = elbow angle (rad, start q1=-pi/2 means arm straight up),
a1/a2 = normalized torques, a3 = release signal, ball z, released flag.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from torque_experiment import checkpoint_paths  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from envs.basketball_torque_env import BasketballTorqueEnv, TorqueConfig  # noqa: E402

SHOW_TIMES = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5)


def trace(run, steps, target, seed):
    torch.set_num_threads(1)
    metadata = json.loads((run / 'config.json').read_text())
    cfg = TorqueConfig(**metadata['environment'])
    model_path, norm_path = checkpoint_paths(run, steps)
    raw = BasketballTorqueEnv(cfg)
    vec = VecNormalize.load(norm_path, DummyVecEnv([lambda: raw]))
    vec.training = False
    vec.norm_reward = False
    model = PPO.load(model_path, env=vec, device='cpu')
    obs, _ = raw.reset(seed=seed, options={'target': (target[0], 0., target[1])})
    rows = []
    while True:
        action, _ = model.predict(vec.normalize_obs(obs), deterministic=True)
        rows.append({'t': round(float(raw.data.time), 3), 'q1': float(obs[0]), 'q2': float(obs[1]),
                     'dq1': float(obs[2]), 'dq2': float(obs[3]), 'ball_x': float(obs[4]),
                     'ball_z': float(obs[6]), 'released': int(obs[13]),
                     'a1': float(action[0]), 'a2': float(action[1]), 'a3': float(action[2])})
        obs, _, terminated, truncated, info = raw.step(action)
        if terminated or truncated:
            break
    vec.close()
    return rows, info['termination_reason'], info['is_success']


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--level', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--checkpoint-steps', type=int, default=None)
    parser.add_argument('--target', default='1.25,0.9')
    parser.add_argument('--seed', type=int, default=27000)
    args = parser.parse_args()
    target = tuple(float(v) for v in args.target.split(','))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.runs:
        rows, reason, success = trace(args.level / name, args.checkpoint_steps, target, args.seed)
        with (args.out / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        q1 = [r['q1'] for r in rows]
        print(f'\n== {name}: {reason} success={success}  q1 min {min(q1):.2f} max {max(q1):.2f} '
              f'(joint limit +-2.6)  steps {len(rows)}')
        print('   t    q1     q2    a1     a2     a3   ball_z released')
        for want in SHOW_TIMES:
            row = min(rows, key=lambda r: abs(r['t'] - want))
            print(f"  {row['t']:.2f} {row['q1']:6.2f} {row['q2']:6.2f} {row['a1']:5.2f} "
                  f"{row['a2']:6.2f} {row['a3']:6.2f} {row['ball_z']:7.2f} {row['released']}")


if __name__ == '__main__':
    main()

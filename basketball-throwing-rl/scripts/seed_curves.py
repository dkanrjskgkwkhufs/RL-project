"""Per-seed success curves for one study folder (one panel per condition, one line per seed).

Usage (from basketball-throwing-rl):
  python scripts/seed_curves.py runs/laptop/scale-1
Options: --bin 50000 (window size for the training-time curve)
Writes seed-eval-curves.png (fixed 300-target evaluation at checkpoints, needs summary.csv)
and seed-training-curves.png (success during training, needs <condition>-seed<N>/train.monitor.csv).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = ['#1f77b4', '#d95f02', '#2a9d5c', '#7b3fa0', '#b8860b', '#555555']
TRUE = {'true', '1', '1.0'}


def seed_color(seeds, seed):
    return COLORS[seeds.index(seed) % len(COLORS)]


def eval_figure(folder, conditions, seeds, protocol):
    path = folder / 'summary.csv'
    if not path.is_file():
        print('skip eval curves: summary.csv not found (run summarize_torque_study.py first)')
        return
    data = {}
    for row in csv.DictReader(path.open(newline='', encoding='utf-8')):
        step = row['checkpoint']
        step = 'final' if step == 'final' else int(step)
        data.setdefault((row['condition'], int(row['seed'])), {})[step] = 100 * float(row['success_rate'])
    steps = [*protocol['checkpoint_steps'], 'final']
    xs = [s if s != 'final' else protocol['requested_timesteps'] for s in steps]
    fig, axes = plt.subplots(1, len(conditions), figsize=(4 * len(conditions), 3.8), sharey=True)
    for ax, cond in zip(axes, conditions):
        for seed in seeds:
            series = data.get((cond, seed), {})
            ys = [series.get(s, float('nan')) for s in steps]
            ax.plot(xs, ys, marker='o', color=seed_color(seeds, seed), label=f'seed {seed}')
        ax.set(title=cond, xlabel='Training steps', ylim=(-2, 102))
        ax.grid(alpha=.3)
    axes[0].set_ylabel('Success (%) on fixed 300 targets')
    axes[-1].legend(loc='center right')
    fig.tight_layout()
    out = folder / 'seed-eval-curves.png'
    fig.savefig(out, dpi=150)
    print('saved', out)


def read_monitor(path):
    steps, success, total = [], [], 0
    lines = [line for line in path.open(newline='', encoding='utf-8') if not line.startswith('#')]
    for row in csv.DictReader(lines):
        total += int(float(row['l']))
        steps.append(total)
        success.append(str(row['is_success']).strip().lower() in TRUE)
    return steps, success


def binned(steps, success, size):
    points, edge, hits, count = [], size, 0, 0
    for step, ok in zip(steps, success):
        while step > edge:
            if count:
                points.append((edge - size / 2, 100 * hits / count))
            edge += size
            hits = count = 0
        hits += ok
        count += 1
    if count:
        points.append((edge - size / 2, 100 * hits / count))
    return points


def training_figure(folder, conditions, seeds, size):
    fig, axes = plt.subplots(1, len(conditions), figsize=(4 * len(conditions), 3.8), sharey=True)
    found = False
    for ax, cond in zip(axes, conditions):
        for seed in seeds:
            path = folder / f'{cond}-seed{seed}' / 'train.monitor.csv'
            if not path.is_file():
                continue
            found = True
            points = binned(*read_monitor(path), size)
            ax.plot([p[0] for p in points], [p[1] for p in points],
                    color=seed_color(seeds, seed), label=f'seed {seed}')
        ax.set(title=cond, xlabel='Training steps', ylim=(-2, 102))
        ax.grid(alpha=.3)
    if not found:
        print('skip training curves: no train.monitor.csv found')
        plt.close(fig)
        return
    axes[0].set_ylabel('Success (%) during training')
    axes[-1].legend(loc='center right')
    fig.tight_layout()
    out = folder / 'seed-training-curves.png'
    fig.savefig(out, dpi=150)
    print('saved', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--bin', type=int, default=50000)
    args = parser.parse_args()
    protocol = json.loads((args.folder / 'protocol.json').read_text(encoding='utf-8'))
    conditions, seeds = list(protocol['conditions']), protocol['seeds']
    eval_figure(args.folder, conditions, seeds, protocol)
    training_figure(args.folder, conditions, seeds, args.bin)


if __name__ == '__main__':
    main()
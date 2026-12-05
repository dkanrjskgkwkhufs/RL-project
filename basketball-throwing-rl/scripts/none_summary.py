"""Quick summary for a none-only (or any) level: success per seed at each checkpoint.
Usage (from basketball-throwing-rl):
  python scripts/none_summary.py runs/touch2/scale-0.2 [--condition none]
Writes <level>/none-summary.md and prints it. Stdlib only.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ['100000', '250000', '500000', '750000', 'final']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level', type=Path)
    parser.add_argument('--condition', default='none')
    args = parser.parse_args()
    protocol = json.loads((args.level / 'protocol.json').read_text())
    seeds = protocol['seeds']
    lines = [f'## {args.condition}: success /300 per seed and checkpoint', '',
             '| seed | ' + ' | '.join(LABELS) + ' | final reasons | first 200k train success | release t (last 500) |',
             '|---|' + '---:|' * (len(LABELS) + 3)]
    final_ok = 0
    for seed in seeds:
        name = f'{args.condition}-seed{seed}'
        cells = []
        for label in LABELS:
            path = args.level / f'{name}-eval-{label}' / 'evaluation.json'
            cells.append(str(json.loads(path.read_text())['summary']['successes']) if path.exists() else '-')
        final = args.level / f'{name}-eval-final' / 'evaluation.json'
        reasons = ''
        if final.exists():
            report = json.loads(final.read_text())
            if report['summary']['success_rate'] >= 0.5:
                final_ok += 1
            reasons = ', '.join(f'{k}:{v}' for k, v in Counter(
                e['termination_reason'] for e in report['episodes']).most_common(3))
        monitor = args.level / name / 'train.monitor.csv'
        early, release = '-', '-'
        if monitor.exists():
            rows = list(csv.DictReader(monitor.read_text().split('\n', 1)[1].splitlines()))
            cum = n = ok = 0
            for row in rows:
                cum += int(row['l'])
                if cum > 200_000:
                    break
                n += 1
                ok += row['is_success'] in ('True', '1')
            early = f'{100 * ok / max(1, n):.0f}%'
            times = [float(r['release_time_s']) for r in rows[-500:] if r['release_time_s'] not in ('', 'None')]
            release = f'{sum(times) / len(times):.2f}' if times else '-'
        lines.append(f'| {seed} | ' + ' | '.join(cells) + f' | {reasons} | {early} | {release} |')
    lines += ['', f'Seeds with final success >= 50%: **{final_ok}/{len(seeds)}**',
              '(train success in the first 200k steps uses the curriculum hoop size, not the real hoop)']
    text = '\n'.join(lines) + '\n'
    (args.level / 'none-summary.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()

"""Weight sweep: scale base cost weights, train every level from scratch."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from torque_study import make_protocol, run_one, validate_initializations

BASE_TORQUE, BASE_WORK = 0.5, 0.02


def run_level(out, scale, timesteps, seeds, workers):
    protocol = make_protocol(timesteps, seeds)
    protocol['conditions'] = {
        'none': [0., 0.],
        'torque': [BASE_TORQUE * scale, 0.],
        'work': [0., BASE_WORK * scale],
        'both': [BASE_TORQUE * scale, BASE_WORK * scale],
    }
    protocol['weight_scale'] = scale
    out.mkdir(parents=True, exist_ok=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    done = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_one, out, protocol, c, s): (c, s)
                for s in seeds for c in protocol['conditions']}
        for job in as_completed(jobs):
            c, s = jobs[job]
            try:
                result = job.result()
                result['status'] = 'complete'
            except Exception as exc:
                result = {'condition': c, 'seed': s, 'status': 'failed', 'error': str(exc)}
            done.append(result)
            (out / 'status.json').write_text(json.dumps(done, indent=2) + '\n')
            print(f'[scale {scale}]', json.dumps(result), flush=True)
    if any(r['status'] != 'complete' for r in done):
        raise RuntimeError(f'level {scale} incomplete; see status.json and logs')
    configs = [json.loads((out / f'{c}-seed{s}' / 'config.json').read_text())
               for s in seeds for c in protocol['conditions']]
    validate_initializations(configs)
    audit = {'passed': True, 'runs': len(configs),
             'initializations': [{'seed': c['seed'], **c['initialization']} for c in configs]}
    (out / 'initialization-audit.json').write_text(json.dumps(audit, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Parent dir; one subdir per scale')
    parser.add_argument('--scales', type=float, nargs='+', default=[0.2, 0.1, 0.05, 0.02])
    parser.add_argument('--timesteps', type=int, default=1000000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if any(s <= 0 for s in args.scales):
        parser.error('scales must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    for scale in args.scales:
        run_level(args.out / f'scale-{scale:g}', scale, args.timesteps, args.seeds, args.workers)


if __name__ == '__main__':
    main()
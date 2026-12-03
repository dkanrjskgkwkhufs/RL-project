"""Resume an interrupted sweep level: rerun only runs missing from status.json.
Usage (from basketball-throwing-rl):
  python scripts/torque_sweep_resume.py --level runs/new/scale-0.05 --workers 4
Partial folders/logs of unfinished runs are deleted and those runs retrained from scratch
with the same protocol, seed and budget.
"""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from torque_study import run_one, validate_initializations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level', type=Path, required=True, help='e.g. runs/new/scale-0.05')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    out = args.level
    protocol = json.loads((out / 'protocol.json').read_text())
    status_path = out / 'status.json'
    done = json.loads(status_path.read_text()) if status_path.exists() else []
    done = [r for r in done if r['status'] == 'complete']
    finished = {(r['condition'], r['seed']) for r in done}
    todo = [(c, s) for s in protocol['seeds'] for c in protocol['conditions']
            if (c, s) not in finished]
    print(f'finished {len(finished)}, to run {len(todo)}: {todo}', flush=True)
    for c, s in todo:
        name = f'{c}-seed{s}'
        for p in out.glob(f'{name}*'):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, out, protocol, c, s): (c, s) for c, s in todo}
        for job in as_completed(jobs):
            c, s = jobs[job]
            try:
                result = job.result()
                result['status'] = 'complete'
            except Exception as exc:
                result = {'condition': c, 'seed': s, 'status': 'failed', 'error': str(exc)}
            done.append(result)
            status_path.write_text(json.dumps(done, indent=2) + '\n')
            print(f"[resume {out.name}]", json.dumps(result), flush=True)
    if any(r['status'] != 'complete' for r in done):
        raise RuntimeError('level incomplete; see status.json and logs')
    configs = [json.loads((out / f'{c}-seed{s}' / 'config.json').read_text())
               for s in protocol['seeds'] for c in protocol['conditions']]
    validate_initializations(configs)
    audit = {'passed': True, 'runs': len(configs),
             'initializations': [{'seed': c['seed'], **c['initialization']} for c in configs]}
    (out / 'initialization-audit.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()

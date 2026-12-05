"""Hoop-size curriculum study. Everything else (PPO settings, rewards, seeds, budget,
evaluation on the real hoop and the same 300 targets) matches the original study.

Train opening starts at --hoop-start x the real size and shrinks to 1.0 at --anneal-steps
(--schedule geometric: constant ratio per step, default; linear: constant amount per step),
then stays real size. Evaluation always uses the real hoop.

Optional --touch-bonus B --touch-time T --touch-speed V: one-time reward B when, within the first
T seconds, the released ball gets a horizontal or upward speed >= V m/s (i.e. the arm tip hit
or carried it; free fall alone cannot cause that). Default off (B=0, identical to the
curriculum-only study).
Optional --shoulder-penalty P --shoulder-limit L --shoulder-time T: during the first T seconds subtract
P * max(0, shoulder_angle - L) per second (default off, P=0).
Use --hoop-start 1 to test the touch bonus without the curriculum.

Sweep (from basketball-throwing-rl):
  python scripts/torque_curriculum.py sweep --out runs/curr --scales 1 --seeds 42 43 44 45 46 47 --workers 4
Single run:
  python scripts/torque_curriculum.py train --out runs/x --seed 42 --timesteps 2048
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from torque_experiment import METRICS, ROOT, config_for_preset, write_json  # noqa: E402
from torque_study import make_protocol, validate_initializations  # noqa: E402

EXPERIMENT = Path(__file__).with_name('torque_experiment.py')
BASE_TORQUE, BASE_WORK = 0.5, 0.02


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from envs.basketball_curriculum_env import CurriculumTorqueEnv

    class HoopCurriculum(BaseCallback):
        def __init__(self, env, start, anneal_steps, schedule):
            super().__init__()
            self.env, self.start, self.anneal_steps = env, start, anneal_steps
            self.schedule = schedule

        def scale(self):
            if self.start <= 1. or self.anneal_steps <= 0:
                return 1.
            fraction = min(1., self.model.num_timesteps / self.anneal_steps)
            if self.schedule == 'geometric':
                return self.start ** (1. - fraction)
            return self.start + (1. - self.start) * fraction

        def _on_training_start(self):
            self.env.hoop_scale = self.scale()

        def _on_step(self):
            self.env.hoop_scale = self.scale()
            return True

    if args.hoop_start < 1. or args.anneal_steps < 0:
        raise ValueError('hoop-start must be >= 1 and anneal-steps >= 0')
    if args.touch_bonus < 0 or args.touch_time < 0 or args.touch_speed <= 0:
        raise ValueError('touch-bonus/touch-time must be nonnegative and touch-speed positive')
    torch.set_num_threads(1)
    cfg = config_for_preset('time', effort_weight=args.effort_weight, work_weight=args.work_weight,
                            torque_limits=(8., 5.), target=(1.25, 0., .9),
                            target_x_range=(1., 1.5), target_z_range=(.75, 1.1))
    args.out.mkdir(parents=True, exist_ok=False)
    probe = CurriculumTorqueEnv(cfg)
    try:
        check_env(probe, warn=True)
    finally:
        probe.close()
    base_env = CurriculumTorqueEnv(cfg)
    base_env.hoop_scale = args.hoop_start
    base_env.touch_bonus = args.touch_bonus
    base_env.touch_time = args.touch_time
    base_env.touch_speed = args.touch_speed
    base_env.shoulder_penalty = args.shoulder_penalty
    base_env.shoulder_limit = args.shoulder_limit
    base_env.shoulder_time = args.shoulder_time
    raw = Monitor(base_env, filename=str(args.out / 'train'),
                  info_keywords=('is_success', 'termination_reason', 'hoop_scale', *METRICS))
    vec = VecNormalize(DummyVecEnv([lambda: raw]), norm_obs=True, norm_reward=False)
    vec.seed(args.seed)
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                text=True, capture_output=True, check=False)
        metadata = {'preset': 'time', 'seed': args.seed,
                    'requested_timesteps': args.timesteps, 'environment': asdict(cfg),
                    'curriculum': {'type': 'hoop_scale', 'schedule': args.schedule,
                                   'hoop_start': args.hoop_start,
                                   'anneal_steps': args.anneal_steps, 'final_scale': 1.0},
                    'reward_shaping': {'touch_bonus': args.touch_bonus, 'touch_time': args.touch_time,
                                       'touch_speed': args.touch_speed,
                                       'shoulder_penalty': args.shoulder_penalty,
                                       'shoulder_limit': args.shoulder_limit,
                                       'shoulder_time': args.shoulder_time},
                    'ppo': {'n_steps': 1024, 'batch_size': 256,
                            'learning_rate': 3e-4, 'gamma': .99, 'gae_lambda': .95,
                            'n_epochs': 10, 'clip_range': .2, 'ent_coef': .01,
                            'net_arch': [128, 128], 'device': 'cpu'},
                    'observation_normalization': True, 'reward_normalization': False,
                    'git_commit': result.stdout.strip() if result.returncode == 0 else None,
                    'versions': {name: version(name) for name in
                                 ('mujoco', 'gymnasium', 'stable-baselines3', 'numpy', 'torch')},
                    'torch_threads': 1}
        model = PPO('MlpPolicy', vec, seed=args.seed, verbose=1,
                    tensorboard_log=str(args.out / 'tb'),
                    policy_kwargs={'net_arch': [128, 128]},
                    **{k: v for k, v in metadata['ppo'].items() if k != 'net_arch'})
        digest = hashlib.sha256()
        for key, value in sorted(model.policy.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        metadata['initialization'] = {
            'mode': 'from_scratch', 'num_timesteps': model.num_timesteps,
            'observation_count': float(vec.obs_rms.count),
            'policy_sha256': digest.hexdigest()}
        write_json(args.out / 'config.json', metadata)
        started = time.monotonic()
        callbacks = CallbackList([
            CheckpointCallback(save_freq=50_000, save_path=str(args.out / 'checkpoints'),
                               name_prefix='torque_ppo', save_vecnormalize=True),
            HoopCurriculum(base_env, args.hoop_start, args.anneal_steps, args.schedule)])
        model.learn(total_timesteps=args.timesteps, callback=callbacks)
        model.save(args.out / 'final_model')
        vec.save(args.out / 'vecnormalize.pkl')
        metadata['actual_timesteps'] = model.num_timesteps
        metadata['wall_time_s'] = time.monotonic() - started
        write_json(args.out / 'config.json', metadata)
    finally:
        vec.close()


def run_one(out, protocol, condition, seed):
    name = f'{condition}-seed{seed}'
    run = out / name
    torque, work = protocol['conditions'][condition]
    cur = protocol['curriculum']
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    start = time.monotonic()
    with (out / f'{name}.log').open('w') as log:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), 'train', '--out', str(run),
                        '--seed', str(seed), '--timesteps', str(protocol['requested_timesteps']),
                        '--effort-weight', str(torque), '--work-weight', str(work),
                        '--hoop-start', str(cur['hoop_start']),
                        '--anneal-steps', str(cur['anneal_steps']),
                        '--schedule', cur['schedule'],
                        '--touch-bonus', str(protocol['reward_shaping']['touch_bonus']),
                        '--touch-time', str(protocol['reward_shaping']['touch_time']),
                        '--touch-speed', str(protocol['reward_shaping']['touch_speed']),
                        '--shoulder-penalty', str(protocol['reward_shaping']['shoulder_penalty']),
                        '--shoulder-limit', str(protocol['reward_shaping']['shoulder_limit']),
                        '--shoulder-time', str(protocol['reward_shaping']['shoulder_time'])],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        cfg = json.loads((run / 'config.json').read_text())
        validate_initializations([cfg])
        for step in [*protocol['checkpoint_steps'], None]:
            label = str(step) if step is not None else 'final'
            command = [sys.executable, str(EXPERIMENT), 'evaluate', '--run', str(run),
                       '--out', str(out / f'{name}-eval-{label}'),
                       '--seed', str(protocol['evaluation_seed']),
                       '--targets', *[f'{x},{z}' for x, z in protocol['targets_xz']]]
            if step is not None:
                command += ['--checkpoint-steps', str(step)]
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return {'name': name, 'condition': condition, 'seed': seed,
            'wall_time_s': time.monotonic() - start}


def run_level(out, scale, args):
    protocol = make_protocol(args.timesteps, args.seeds)
    protocol['conditions'] = {
        'none': [0., 0.], 'torque': [BASE_TORQUE * scale, 0.],
        'work': [0., BASE_WORK * scale], 'both': [BASE_TORQUE * scale, BASE_WORK * scale]}
    protocol['weight_scale'] = scale
    if args.conditions:
        protocol['conditions'] = {k: v for k, v in protocol['conditions'].items()
                                  if k in args.conditions}
    protocol['curriculum'] = {'type': 'hoop_scale', 'schedule': args.schedule,
                              'hoop_start': args.hoop_start,
                              'anneal_steps': args.anneal_steps, 'final_scale': 1.0}
    protocol['reward_shaping'] = {'touch_bonus': args.touch_bonus, 'touch_time': args.touch_time,
                                  'touch_speed': args.touch_speed,
                                  'shoulder_penalty': args.shoulder_penalty,
                                  'shoulder_limit': args.shoulder_limit,
                                  'shoulder_time': args.shoulder_time}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    done, reused = [], set()
    if args.reuse_from:
        # Copy finished runs whose condition weights and every training setting are identical.
        src = args.reuse_from
        source = json.loads((src / 'protocol.json').read_text())
        for key in ('requested_timesteps', 'seeds', 'checkpoint_steps', 'targets_xz',
                    'curriculum', 'reward_shaping', 'evaluation_seed'):
            if source.get(key) != protocol.get(key):
                raise ValueError(f'--reuse-from protocol differs in {key}')
        finished = {(r['condition'], r['seed']): r for r in
                    json.loads((src / 'status.json').read_text()) if r['status'] == 'complete'}
        for condition, weights in protocol['conditions'].items():
            if source['conditions'].get(condition) != weights:
                continue
            for seed in args.seeds:
                if (condition, seed) not in finished:
                    continue
                for path in src.glob(f'{condition}-seed{seed}*'):
                    target = out / path.name
                    shutil.copytree(path, target) if path.is_dir() else shutil.copy2(path, target)
                done.append({**finished[(condition, seed)], 'reused_from': str(src)})
                reused.add((condition, seed))
        (out / 'status.json').write_text(json.dumps(done, indent=2) + '\n')
        print(f'[curriculum scale {scale}] reused {len(reused)} finished runs from {src}', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, out, protocol, c, s): (c, s)
                for s in args.seeds for c in protocol['conditions'] if (c, s) not in reused}
        for job in as_completed(jobs):
            c, s = jobs[job]
            try:
                result = job.result()
                result['status'] = 'complete'
            except Exception as exc:
                result = {'condition': c, 'seed': s, 'status': 'failed', 'error': str(exc)}
            done.append(result)
            (out / 'status.json').write_text(json.dumps(done, indent=2) + '\n')
            print(f'[curriculum scale {scale}]', json.dumps(result), flush=True)
    if any(r['status'] != 'complete' for r in done):
        raise RuntimeError(f'level {scale} incomplete; see status.json and logs')
    configs = [json.loads((out / f'{c}-seed{s}' / 'config.json').read_text())
               for s in args.seeds for c in protocol['conditions']]
    validate_initializations(configs)
    audit = {'passed': True, 'runs': len(configs),
             'initializations': [{'seed': c['seed'], **c['initialization']} for c in configs]}
    (out / 'initialization-audit.json').write_text(json.dumps(audit, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    t = commands.add_parser('train')
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--timesteps', type=int, default=1_000_000)
    t.add_argument('--effort-weight', type=float, default=0.)
    t.add_argument('--work-weight', type=float, default=0.)
    t.add_argument('--hoop-start', type=float, default=3.0)
    t.add_argument('--anneal-steps', type=int, default=600_000)
    t.add_argument('--schedule', choices=('geometric', 'linear'), default='geometric')
    t.add_argument('--touch-bonus', type=float, default=0.0)
    t.add_argument('--touch-time', type=float, default=0.3)
    t.add_argument('--touch-speed', type=float, default=0.5)
    t.add_argument('--shoulder-penalty', type=float, default=0.0)
    t.add_argument('--shoulder-limit', type=float, default=-1.0)
    t.add_argument('--shoulder-time', type=float, default=0.5)
    s = commands.add_parser('sweep')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--scales', type=float, nargs='+', default=[1.0])
    s.add_argument('--timesteps', type=int, default=1_000_000)
    s.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46, 47])
    s.add_argument('--workers', type=int, default=4)
    s.add_argument('--reuse-from', type=Path, default=None,
                   help='Level folder whose identical finished runs (e.g. none) are copied, not retrained')
    s.add_argument('--conditions', nargs='+', choices=('none', 'torque', 'work', 'both'), default=None,
                   help='Run only these conditions (e.g. --conditions none for method search)')
    s.add_argument('--hoop-start', type=float, default=3.0)
    s.add_argument('--anneal-steps', type=int, default=600_000)
    s.add_argument('--schedule', choices=('geometric', 'linear'), default='geometric')
    s.add_argument('--touch-bonus', type=float, default=0.0)
    s.add_argument('--touch-time', type=float, default=0.3)
    s.add_argument('--touch-speed', type=float, default=0.5)
    s.add_argument('--shoulder-penalty', type=float, default=0.0)
    s.add_argument('--shoulder-limit', type=float, default=-1.0)
    s.add_argument('--shoulder-time', type=float, default=0.5)
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
        return
    if args.hoop_start < 1. or args.anneal_steps < 0 or any(x <= 0 for x in args.scales):
        parser.error('hoop-start >= 1, anneal-steps >= 0, scales > 0 required')
    args.out.mkdir(parents=True, exist_ok=True)
    for scale in args.scales:
        run_level(args.out / f'scale-{scale:g}', scale, args)


if __name__ == '__main__':
    main()

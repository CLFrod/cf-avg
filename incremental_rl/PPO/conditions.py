"""Launch the PPO six-condition study (or preview it with --dry_run)."""
import argparse
import itertools
import json
from pathlib import Path
import shlex
import sys

from incremental_rl.PPO import ppo

ENVS = ('Hopper-v4', 'Ant-v4', 'Humanoid-v4')
SEEDS = (42, 43, 44, 45, 46)
STEPS = 12_000_000
ROOT = Path('results/ppo_6cond')
MODS = {
    'base': {},
    'moon_gravity': {'gravity': -1.62},
    'moon_adapted_angle_pm0.5': {'gravity': -1.62},
    'gear_x2': {'gear_scale': 2.0},
    'slippery_friction_x0.3': {'friction_scale': 0.3},
    'heavy_mass_x2': {'mass_scale': 2.0},
}
MOON_HEALTH = {
    'Hopper-v4': {'healthy_angle_range': [-0.5, 0.5]},
    'Ant-v4': {'healthy_z_range': [0.2, 2.5]},
    'Humanoid-v4': {'healthy_z_range': [1.0, 3.5]},
}


def condition_schedule(env, condition, shift):
    if condition == 'base':
        return []
    event = {'step': shift, 'mods': MODS[condition].copy()}
    if condition == 'moon_adapted_angle_pm0.5':
        event['env_kwargs'] = MOON_HEALTH[env].copy()
    return [event]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--envs', nargs='+', choices=ENVS, default=ENVS)
    parser.add_argument('--conditions', nargs='+', choices=MODS, default=list(MODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--N', type=int, default=STEPS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--results_root', type=Path, default=ROOT)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if args.N < 2 or args.N % 2:
        parser.error('choose a positive even N for equal halves')
    for env, condition, seed in itertools.product(args.envs, args.conditions, args.seeds):
        folder = args.results_root / env / condition / f'seed-{seed}'
        argv = ['--env', env, '--seed', str(seed), '--N', str(args.N), '--device', args.device,
                '--results_dir', str(folder), '--description', condition,
                '--save_model', '--debug', '--checkpoint', '100000', '--n_eval', '0']
        events = condition_schedule(env, condition, args.N // 2)
        if events:
            argv += ['--schedule', json.dumps(events)]
        print(shlex.join([sys.executable, '-m', 'incremental_rl.PPO.ppo', *argv]), flush=True)
        if not args.dry_run:
            ppo.main(ppo.get_parser().parse_args(argv))


if __name__ == '__main__':
    main()

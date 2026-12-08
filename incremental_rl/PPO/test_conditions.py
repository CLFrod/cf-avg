import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np
import torch

from incremental_rl.PPO import env_mods, ppo
from incremental_rl.PPO.conditions import ENVS, MODS, MOON_HEALTH, condition_schedule
from incremental_rl.PPO.condition_summary import summarize


class StudyTests(unittest.TestCase):
    def test_each_condition_across_all_envs(self):
        for env_id in ENVS:
            for name in MODS:
                with self.subTest(env=env_id, condition=name), gym.make(env_id) as env:
                    env.reset(seed=42)
                    model = env.unwrapped.model
                    schedule = env_mods.Schedule(env, condition_schedule(env_id, name, 2), log=lambda _: None)
                    fields = ('body_mass', 'body_inertia', 'actuator_gear', 'geom_friction')
                    originals = {k: getattr(model, k).copy() for k in fields}
                    health_key, new_bounds = next(iter(MOON_HEALTH[env_id].items()))
                    old_bounds = getattr(env.unwrapped, '_' + health_key)
                    for t in schedule.steps(4):
                        active = t >= 2
                        for field in fields:
                            factor = 1
                            if active and name == 'heavy_mass_x2' and field in ('body_mass', 'body_inertia'):
                                factor = 2
                            if active and name == 'gear_x2' and field == 'actuator_gear':
                                factor = 2
                            if active and name == 'slippery_friction_x0.3' and field == 'geom_friction':
                                factor = 0.3
                            np.testing.assert_array_equal(getattr(model, field), originals[field] * factor)
                        moon = active and name in ('moon_gravity', 'moon_adapted_angle_pm0.5')
                        np.testing.assert_allclose(model.opt.gravity, [0, 0, -1.62 if moon else -9.81])
                        bounds = new_bounds if active and name == 'moon_adapted_angle_pm0.5' else old_bounds
                        np.testing.assert_array_equal(getattr(env.unwrapped, '_' + health_key), bounds)
                        env.step(np.zeros(env.action_space.shape))

    def test_resume_at_and_after_mass_and_health_shift(self):
        schedule = [{'step': 16, 'mods': {'mass_scale': 2, 'gear_scale': 2, 'gravity': -1.62},
                     'env_kwargs': {'healthy_angle_range': [-0.5, 0.5]}},
                    {'step': 32, 'mods': {'friction_scale': 0.3}}]
        flags = ['--env', 'Hopper-v4', '--seed', '42', '--rollout_steps', '16', '--batch_size', '8',
                 '--update_epochs', '1', '--save_model', '--device', 'cpu', '--schedule', json.dumps(schedule),
                 '--env_mods', '{"friction_scale":0.7}', '--env_kwargs', '{"max_episode_steps":12}']

        def train(folder, n, *extra):
            ppo.main(ppo.get_parser().parse_args(flags + ['--results_dir', str(folder), '--N', str(n), *extra]))
            self.assertEqual(np.loadtxt(next(folder.glob('*_returns.txt')), ndmin=2)[0].sum(), n)
            return next(folder.glob('*_checkpoint.pt'))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = torch.load(train(root / 'full', 53), weights_only=False)
            for split in (16, 32):
                ckpt = train(root / f'first{split}', split)
                path = train(root / f'second{split}', 53, '--load_model', str(ckpt))
                b = torch.load(path, weights_only=False)
                for key in ('physics', 'returns', 'episode', 'losses'):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(b['physics']['mods']['friction_scale'], 0.3)
                self.assertEqual(b['physics']['env_kwargs']['healthy_angle_range'], [-0.5, 0.5])
                np.testing.assert_array_equal(a['simulator']['integration'], b['simulator']['integration'])

    def test_summary_known_returns(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'returns.txt'
            # 21 episode endings at 5k, 15k, ..., 205k. The last ten in the 200k
            # window are zero. The two early 8s give the best window a mean of 8.
            lengths = [5000] + [10000] * 20
            np.savetxt(path, [lengths, [8., 8.] + [0.] * 19])
            self.assertEqual(summarize(path, sum(lengths)), (8., 0.))
            np.savetxt(path, [lengths, list(range(21))])
            self.assertEqual(summarize(path, sum(lengths)), (14.5, 14.5))
            with self.assertRaises(ValueError):
                summarize(path, 12_000_000)

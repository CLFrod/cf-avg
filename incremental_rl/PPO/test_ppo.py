"""Regression checks for shift timing, time-limit bootstrapping, and mid-episode resume."""
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from incremental_rl.dynamics import Dynamics
from incremental_rl.PPO.agent import advantages
from incremental_rl.PPO.ppo import get_parser, main


class PPOTests(unittest.TestCase):
    def test_gae_episode_boundaries(self):
        # Normal transition followed by a time limit, then a terminal, then rollout cutoff.
        result = advantages(np.ones(4), np.array([1., 2., 3., 4.]),
                            np.array([2., 8., 99., 10.]), np.array([False, False, True, False]),
                            np.array([False, True, True, False]), gamma=0.5, gae_lambda=0.8)
        np.testing.assert_allclose(result, [2.2, 3., -2., 2.])

    def test_combined_shift_and_restoration(self):
        args = get_parser().parse_args(['--dynamics_schedule', '2:0.2', '--gravity_schedule', '2:0.5,4:1',
                                        '--damping_schedule', '2:2,4:3', '--damping_joints', '1', '--do_not_save'])
        with gym.make('Hopper-v4') as env:
            shifts = Dynamics(env, args)
            model = env.unwrapped.model
            friction = model.geom_friction.copy()
            env.reset(seed=42)
            for t in range(3):
                env.step(np.zeros(3))
                np.testing.assert_array_equal(model.geom_friction, friction)
                shifts.after_step(t)
            friction[0, 0] = 0.2
            np.testing.assert_array_equal(model.geom_friction, friction)
            np.testing.assert_allclose(model.opt.gravity, shifts.base_gravity * 0.5)
            self.assertEqual(len(shifts.joints), 1)
            expected = shifts.base_damping.copy()
            expected[shifts.joints] *= 2
            np.testing.assert_allclose(model.dof_damping, expected)
            shifts.after_step(3)
            shifts.after_step(4)
            expected = shifts.base_damping.copy()
            expected[shifts.joints] *= 3
            np.testing.assert_allclose(model.dof_damping, expected)
            np.testing.assert_array_equal(model.opt.gravity, shifts.base_gravity)

    def test_matched_dof_seed_survives_replay_draws_and_resume(self):
        args = get_parser().parse_args(['--damping_schedule', '0:2,1:3', '--damping_joints', '1',
                                        '--damping_seed', '7', '--do_not_save'])
        with gym.make('Hopper-v4') as e1, gym.make('Hopper-v4') as e2, gym.make('Hopper-v4') as fresh:
            a, b = Dynamics(e1, args), Dynamics(e2, args)
            a.after_step(0)
            np.random.randint(0, 100, size=256)  # SAC also advances its replay RNG
            b.after_step(0)
            self.assertEqual(a.joints, b.joints)
            b = Dynamics(fresh, args)
            b.restore(a.state(), 1)
            a.after_step(1)
            b.after_step(1)
            self.assertEqual(a.joints, b.joints)
            np.testing.assert_array_equal(e1.unwrapped.model.dof_damping, fresh.unwrapped.model.dof_damping)

    def test_resume_matches_uninterrupted_training(self):
        common = ['--env', 'Hopper-v4', '--device', 'cpu', '--save_model', '--rollout_steps', '32',
                  '--batch_size', '16', '--update_epochs', '2', '--damping_joints', '1',
                  '--damping_schedule', '20:2,60:0.5', '--gravity_schedule', '31:0.5',
                  '--dynamics_schedule', '32:0.2']
        def run(folder, steps, *extra):
            args = get_parser().parse_args(common + ['--N', str(steps), '--results_dir', str(folder), *extra])
            main(args)
            return next(folder.glob('*_checkpoint.pt'))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = run(root / 'full', 77)
            split = run(root / 'split', 32)
            resumed = run(root / 'resume', 77, '--load_model', str(split))
            a, b = (torch.load(p, weights_only=False) for p in (full, resumed))
            self.assertEqual(a['steps'], 77)
            self.assertEqual(a['agent']['num_updates'], 10)  # includes the final 13-step rollout
            for key in ('physics', 'lengths', 'returns', 'episode', 'losses'):
                self.assertEqual(a[key], b[key])
            for key in ('actor', 'critic'):
                for name, weight in a['agent'][key].items():
                    torch.testing.assert_close(weight, b['agent'][key][name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

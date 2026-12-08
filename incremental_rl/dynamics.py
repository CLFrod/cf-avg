"""MuJoCo shift schedules used by the SAC and PPO continuous-control runs."""
import bisect
from pathlib import Path

import numpy as np


def add_dynamics_args(parser):
    parser.add_argument('--dynamics_schedule', default='', help='step:ground_sliding_friction pairs, comma-separated')
    parser.add_argument('--damping_schedule', default='', help='step:joint_damping_multiplier pairs, comma-separated')
    parser.add_argument('--damping_joints', type=int, default=0, help='random nonzero-damping DOFs per flip (0 = all)')
    parser.add_argument('--damping_seed', type=int, default=None,
                        help='independent seed for matching random DOFs across algorithms')
    parser.add_argument('--gravity_schedule', default='', help='step:gravity_multiplier pairs, comma-separated')


def parse_schedule(spec):
    return sorted((int(step), float(value)) for step, value in
                  (entry.split(':') for entry in spec.split(',') if entry.strip()))


class Dynamics:
    def __init__(self, env, args):
        self.model = env.unwrapped.model
        self.base_gravity = self.model.opt.gravity.copy()
        self.base_damping = self.model.dof_damping.copy()
        self.eligible = np.flatnonzero(self.base_damping)
        self.count = getattr(args, 'damping_joints', 0)
        seed = getattr(args, 'damping_seed', None)
        self.rng = np.random if seed is None else np.random.RandomState(seed)
        if self.count < 0:
            raise ValueError('--damping_joints must be nonnegative')
        self.schedules = {
            'friction': parse_schedule(getattr(args, 'dynamics_schedule', '')),
            'damping': parse_schedule(getattr(args, 'damping_schedule', '')),
            'gravity': parse_schedule(getattr(args, 'gravity_schedule', '')),
        }
        self.indices = dict.fromkeys(self.schedules, 0)
        self.flip_steps = sorted({step for events in self.schedules.values() for step, _ in events})
        self.damping_scale = self.gravity_scale = 1.0
        self.joints = None if self.count == 0 else []
        self.log_dir = None if args.do_not_save else Path(args.results_dir)

    def log(self, kind, step, detail, event=''):
        line = f'[step {step}] {detail}'
        prefix = f'{event}: ' if event else ''
        print(f'[step {step}] {prefix}{detail}', flush=True)
        if self.log_dir is not None and kind != 'friction':
            path = self.log_dir / f'{self.run_id}_{kind}_changes.log'
            try:
                with path.open('a') as f:
                    print(line, file=f)
            except OSError as error:
                print(f'Could not append {path}: {error}', flush=True)

    def apply_damping(self, step, event='damping flip'):
        damping = self.model.dof_damping
        damping[:] = self.base_damping
        ids = self.eligible if self.joints is None else self.joints
        damping[ids] = self.base_damping[ids] * self.damping_scale
        detail = ', '.join(
            f'{self.model.joint(int(self.model.dof_jntid[i])).name} (dof {i}): '
            f'{self.base_damping[i]:.4g} -> {damping[i]:.4g}' for i in ids)
        self.log('damping', step, f'dof_damping x{self.damping_scale:g} on {detail}', event)

    def apply_gravity(self, step, event='gravity flip'):
        self.model.opt.gravity[:] = self.base_gravity * self.gravity_scale
        vector = ', '.join(f'{x:.4g}' for x in self.model.opt.gravity)
        base = ', '.join(f'{x:.4g}' for x in self.base_gravity)
        self.log('gravity', step, f'gravity x{self.gravity_scale:g} -> [{vector}] (base [{base}])', event)

    def after_step(self, t):
        # SAC consumes at most one due entry per channel after this zero-based transition.
        for kind, events in self.schedules.items():
            index = self.indices[kind]
            if index == len(events) or t < events[index][0]:
                continue
            value = events[index][1]
            self.indices[kind] += 1
            if kind == 'friction':
                self.model.geom_friction[0, 0] = value
                self.log(kind, t, f'ground sliding friction -> {value}')
            elif kind == 'damping':
                self.damping_scale = value
                if self.count:
                    self.joints = self.rng.choice(self.eligible, min(self.count, len(self.eligible)),
                                                   replace=False).tolist()
                self.apply_damping(t)
            else:
                self.gravity_scale = value
                self.apply_gravity(t)

    def state(self):
        return dict(friction=float(self.model.geom_friction[0, 0]), damping_scale=self.damping_scale,
                    damping_joints=self.joints, gravity_scale=self.gravity_scale, schedule_indices=self.indices.copy(),
                    damping_rng=self.rng.get_state() if self.rng is not np.random else None)

    def restore(self, meta, start):
        for kind, events in self.schedules.items():
            self.indices[kind] = meta.get('schedule_indices', {}).get(
                kind, bisect.bisect_left([s for s, _ in events], start))
        if self.rng is not np.random and meta.get('damping_rng') is not None:
            self.rng.set_state(meta['damping_rng'])

        def restored(kind, key, default):
            index = self.indices[kind]
            if meta.get(key) is not None:
                return meta[key]
            return self.schedules[kind][index - 1][1] if index else default

        self.model.geom_friction[0, 0] = restored('friction', 'friction', self.model.geom_friction[0, 0])
        self.joints = meta.get('damping_joints', self.joints)
        self.damping_scale = restored('damping', 'damping_scale', 1.0)
        self.gravity_scale = restored('gravity', 'gravity_scale', 1.0)
        self.apply_damping(start - 1, 'resume: restored damping')
        self.apply_gravity(start - 1, 'resume: restored gravity')

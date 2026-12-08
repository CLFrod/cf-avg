"""Run clipped PPO with MuJoCo dynamics shifts and per-run artifacts."""
import argparse
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import wandb

from incremental_rl.dynamics import Dynamics, add_dynamics_args
from incremental_rl.experiment_tracker import ExperimentTracker, record_video
from incremental_rl.PPO import env_mods
from incremental_rl.PPO.agent import PPO
from incremental_rl.utils import save_learning_curve, save_loss_curve, save_returns, set_one_thread


def widths(spec):
    sizes = [int(x) for x in spec.split(',')]
    if min(sizes) < 1:
        raise argparse.ArgumentTypeError('hidden sizes must be positive')
    return sizes


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', default='Humanoid-v4')
    parser.add_argument('--N', type=int, default=10001000)
    parser.add_argument('--seed', type=int, default=42)
    add_dynamics_args(parser)
    parser.add_argument('--env_mods', type=json.loads, default={}, help='initial MuJoCo modifications as a JSON object')
    parser.add_argument('--env_kwargs', type=json.loads, default={}, help='Gymnasium constructor settings as a JSON object')
    parser.add_argument('--schedule', type=json.loads, default=[], help='JSON list of before-step physics/health changes')
    parser.add_argument('--actor_lr', type=float, default=3e-4)
    parser.add_argument('--critic_lr', type=float, default=3e-4)
    parser.add_argument('--actor_hidden_sizes', type=widths, default='256,256')
    parser.add_argument('--critic_hidden_sizes', type=widths, default='256,256')
    parser.add_argument('--nn_activation', choices=['relu', 'tanh', 'sigmoid', 'leaky_relu'], default='relu')
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--clip_ratio', type=float, default=0.2)
    parser.add_argument('--rollout_steps', type=int, default=2048)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--update_epochs', type=int, default=10)
    parser.add_argument('--value_coef', type=float, default=0.5)
    parser.add_argument('--entropy_coef', type=float, default=0.)
    parser.add_argument('--max_grad_norm', type=float, default=0.5)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--checkpoint', type=int, default=10000,
                        help='minimum transitions between snapshots, saved after a rollout update')
    parser.add_argument('--results_dir', default='./results')
    parser.add_argument('--description', default='')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--do_not_save', action='store_true')
    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--load_model', default='', help='PPO checkpoint to continue')
    parser.add_argument('--wandb_mode', default='disabled', choices=['disabled', 'offline', 'online'])
    parser.add_argument('--n_eval', default=0, type=int)
    return parser


def simulator_state(env):
    base = env.unwrapped
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(base.model, spec))
    mujoco.mj_getState(base.model, base.data, state, spec)
    return dict(integration=state, elapsed=env.get_wrapper_attr('_elapsed_steps'),
                rng=base.np_random.bit_generator.state)


def restore_simulator(env, state):
    base = env.unwrapped
    mujoco.mj_setState(base.model, base.data, state['integration'], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(base.model, base.data)
    env.set_wrapper_attr('_elapsed_steps', state['elapsed'])
    base.np_random.bit_generator.state = state['rng']


def main(args):
    started = time.perf_counter()
    if min(args.N, args.rollout_steps, args.batch_size, args.update_epochs, args.checkpoint) < 1:
        raise ValueError('N, rollout_steps, batch_size, update_epochs and checkpoint must be positive')
    set_one_thread()
    args.algo = 'ppo'
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        args.device = 'cpu'
    if not isinstance(args.env_mods, dict) or not isinstance(args.env_kwargs, dict) or not isinstance(args.schedule, list):
        raise ValueError('env_mods and env_kwargs must be JSON objects and schedule must be a JSON list')
    if (args.env_mods or args.schedule) and (args.dynamics_schedule or args.gravity_schedule or args.damping_schedule):
        raise ValueError('choose either JSON physics settings or legacy after-step schedules')
    if args.schedule:
        env_mods.validate(args.env, args.env_kwargs, args.env_mods, args.schedule)
    env = env_mods.make_env(args.env, args.env_kwargs, render_mode='rgb_array', width=640, height=480)
    try:
        return train(args, env, started)
    finally:
        env.close()


def train(args, env, started):
    if args.env_mods:
        print(f'[env_mods] initial: {env_mods.apply(env, args.env_mods)}', flush=True)
    schedule = env_mods.Schedule(env, args.schedule, initial_mods=args.env_mods, initial_kwargs=args.env_kwargs)
    legacy = Dynamics(env, args) if not (args.schedule or args.env_mods) else None
    flip_steps = legacy.flip_steps if legacy else schedule.switch_steps
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.obs_dim, = env.observation_space.shape
    args.action_dim, = env.action_space.shape
    agent = PPO(args)
    obs, _ = env.reset()
    expt = ExperimentTracker(args, flip_steps=flip_steps)
    if legacy:
        legacy.run_id = expt.run_id
    stem = Path(args.results_dir) / expt.run_id
    checkpoint = Path(f'{stem}_checkpoint.pt')
    config = {k: getattr(args, k) for k in ('env', 'seed', 'dynamics_schedule', 'damping_schedule',
              'damping_joints', 'gravity_schedule', 'actor_hidden_sizes', 'critic_hidden_sizes', 'nn_activation',
              'gamma', 'gae_lambda', 'rollout_steps', 'clip_ratio', 'value_coef', 'entropy_coef',
              'beta1', 'actor_lr', 'critic_lr', 'update_epochs', 'batch_size', 'max_grad_norm')}
    if args.damping_seed is not None:
        config['damping_seed'] = args.damping_seed
    # Keep old checkpoint configs comparable when no JSON options were supplied.
    config.update({k: getattr(args, k) for k in ('env_mods', 'env_kwargs', 'schedule') if getattr(args, k)})
    start = 0
    returns, lengths, losses = [], [], []
    ep_return = ep_mod_action = ep_entropy = 0.
    ep_len = 0
    stats = {}
    if args.load_model:
        saved = torch.load(args.load_model, map_location='cpu', weights_only=False)
        if saved['config'] != config:
            raise ValueError('resume with the same simulator, schedules and PPO hyperparameters')
        start = saved['steps']
        if start >= args.N:
            raise ValueError('N must exceed the completed checkpoint step count')
        if legacy:
            legacy.restore(saved['physics'], start)
        else:
            schedule.restore_before(start)
        restore_simulator(env, saved['simulator'])
        obs = saved['obs']
        agent.restore(saved['agent'])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng'] is not None and args.device.startswith('cuda'):
            torch.cuda.set_rng_state(saved['cuda_rng'], args.device)
        np.random.set_state(saved['np_rng'])
        returns, lengths, losses = saved['returns'], saved['lengths'], saved['losses']
        ep_len, ep_return, ep_mod_action, ep_entropy = saved['episode']
        stats = saved['stats']
        print(f'Resumed at {start:,} completed steps', flush=True)

    def save_checkpoint(steps):
        state = dict(steps=steps, config=config, agent=agent.state(), physics=legacy.state() if legacy else
                     dict(mods=schedule.current_mods, env_kwargs=schedule.current_kwargs),
                     simulator=simulator_state(env), obs=obs, returns=returns, lengths=lengths,
                     episode=(ep_len, ep_return, ep_mod_action, ep_entropy), losses=losses, stats=stats,
                     np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(args.device) if args.device.startswith('cuda') else None)
        torch.save(state, f'{checkpoint}.tmp')
        os.replace(f'{checkpoint}.tmp', checkpoint)
        print(f'[step {steps}] checkpoint saved to {checkpoint}', flush=True)

    def episode_metrics(steps, partial):
        return {**{f'train/{k}': v for k, v in stats.items()}, 'step': steps, 'episode': len(lengths) + int(partial),
                'return': ep_return, 'ep_len': ep_len, 'partial': partial, 'entropy': ep_entropy / ep_len,
                'mod_action': ep_mod_action / ep_len, 'train/num_updates': agent.num_updates}

    rollout = []
    last_checkpoint = start
    gaussian_entropy = agent.entropy()
    with wandb.init(project='avg', entity='gauthamv', name=expt.exp_name, config=vars(args),
                    dir=args.results_dir, mode=args.wandb_mode) as run:
        for t in schedule.steps(args.N, start=start):
            action, (latent, old_logp) = agent.compute_action(obs)
            sim_action = action.cpu().numpy()
            next_obs, reward, terminated, truncated, _ = env.step(sim_action)
            if legacy:
                legacy.after_step(t)
            ended = terminated or truncated
            rollout.append((obs, latent, old_logp, reward, next_obs, terminated, ended))
            obs = next_obs
            ep_len += 1
            ep_return += float(reward)
            ep_mod_action += float(np.abs(sim_action).mean())
            ep_entropy += gaussian_entropy
            steps = t + 1
            if len(rollout) == args.rollout_steps or steps == args.N:
                stats = agent.update(rollout)
                rollout.clear()
                gaussian_entropy = agent.entropy()
                losses.append((steps, stats['actor_loss'], stats['critic_loss'], stats['approx_kl'],
                               stats['entropy'], stats['clip_fraction']))
                if args.debug:
                    run.log({f'train/{k}': v for k, v in stats.items()}, step=steps)
            if ended:
                returns.append(ep_return)
                lengths.append(ep_len)
                if args.debug:
                    metrics = episode_metrics(steps, False)
                    expt.dump(steps, returns, lengths, metrics)
                    run.log({'train/episode_return': ep_return, 'train/episode': len(lengths)}, step=steps)
                obs, _ = env.reset()
                ep_return = ep_mod_action = ep_entropy = 0.
                ep_len = 0
            if args.save_model and not args.do_not_save and not rollout:
                if steps - last_checkpoint >= args.checkpoint or steps == args.N:
                    save_checkpoint(steps)
                    last_checkpoint = steps

        if ep_len:
            if args.debug and not args.do_not_save:
                expt.log_episode_metrics(episode_metrics(args.N, True))
            returns.append(ep_return)
            lengths.append(ep_len)
        if not args.do_not_save:
            if args.debug:
                expt.learning_curve(returns, lengths)
            else:
                save_returns(returns, lengths, expt.rets_path)
            save_learning_curve(returns, lengths, flip_steps, f'{stem}_learning_curve.png')
            save_loss_curve(losses, flip_steps, f'{stem}_loss_curve.png', diagnostic='clip_fraction')
    print(f'Training finished at {args.N:,} steps in {time.perf_counter() - started:.3f}s', flush=True)
    if args.n_eval and not args.do_not_save:
        record_video(env, agent, num_episodes=args.n_eval, video_filename=f'{stem}.mp4')
    return lengths, returns


if __name__ == '__main__':
    main(get_parser().parse_args())

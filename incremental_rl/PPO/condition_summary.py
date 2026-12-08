"""Plot per-seed peak and final smoothed training returns for the six PPO conditions."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from incremental_rl.PPO.conditions import ENVS, MODS, ROOT, SEEDS, STEPS
from incremental_rl.utils import smoothed_curve


def summarize(path, steps, tick=10_000, window=100_000):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[0] != 2 or not np.isfinite(data).all():
        raise ValueError('expected two finite rows of episode lengths and returns')
    lengths, returns = data
    if np.any(lengths <= 0) or np.any(lengths != np.floor(lengths)) or lengths.sum() != steps:
        raise ValueError(f'expected {steps:,} steps, found episode lengths totalling {lengths.sum():g}')
    options = dict(x_tick=tick, window_len=window)
    curve, ticks = smoothed_curve(returns, lengths, **options)
    if np.any(returns == 0):
        _, occupied = smoothed_curve(np.ones_like(returns), lengths, **options)
        filled = np.zeros(len(occupied))
        filled[np.searchsorted(occupied, ticks)] = curve
        curve = filled
    if not len(curve):
        raise ValueError('no episodes ended inside a sampled window')
    return float(curve.max()), float(curve[-1])


def collect(args, env):
    values = {}
    for condition in args.conditions:
        points = []
        for seed in args.seeds:
            folder = args.results_root / env / condition / f'seed-{seed}'
            valid = []
            for path in sorted(folder.glob('*_returns.txt')):
                try:
                    valid.append((path, summarize(path, args.N, args.x_tick, args.window)))
                except (ValueError, OSError) as error:
                    print(f'Skipping {path}: {error}', file=sys.stderr)
            if valid:
                if len(valid) > 1:
                    print(f'Multiple completed runs in {folder}; using {valid[-1][0].name}', file=sys.stderr)
                points.append(valid[-1][1])
            else:
                print(f'No completed return series in {folder}', file=sys.stderr)
        values[condition] = np.array(points).reshape(-1, 2)
    return values


def plot(args, env, values):
    colors = dict(zip(MODS, ('#367dd3', '#e87843', '#37aa87', '#e4a321', '#de81ac', '#278735')))
    adapted = {'Hopper-v4': 'pitch ±0.5 rad', 'Ant-v4': 'height 0.2–2.5 m', 'Humanoid-v4': 'height 1–3.5 m'}
    labels = dict(zip(MODS, ('Base', 'Moon\ng = 1.62', f'Moon\n{adapted[env]}',
                             'Gear ×2', 'Slippery\nfriction ×0.3', 'Heavy\nmass ×2')))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.5, 8))
    counts = [len(points) for points in values.values()]
    count_text = str(min(counts)) if min(counts) == max(counts) else f'{min(counts)}–{max(counts)}'
    fig.suptitle(f'PPO · {env} return per dynamics condition (n = {count_text} seeds)', fontsize=14)
    for metric, (ax, title) in enumerate(zip(axes, ('Peak return', 'Final return'))):
        for x, (name, points) in enumerate(values.items()):
            if len(points) == 0:
                continue
            scores = points[:, metric]
            mean, sd = scores.mean(), scores.std(ddof=0)
            jitter = np.linspace(-0.18, 0.18, len(scores)) if len(scores) > 1 else np.zeros(1)
            ax.bar(x, mean, width=0.62, color=colors[name], alpha=0.9, zorder=2)
            ax.errorbar(x, mean, yerr=sd, fmt='none', ecolor='#424242', capsize=4, zorder=3)
            ax.scatter(x + jitter, scores, color=colors[name], edgecolor='white', linewidth=1.2, s=35, zorder=4)
            ax.annotate(f'{mean:,.0f}', (x, max(mean + sd, scores.max())),
                        xytext=(0, 6), textcoords='offset points', ha='center', fontsize=9)
        ax.set_ylabel(title)
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.margins(y=0.15)
    axes[-1].set_xticks(range(len(values)), [labels[name] for name in values])
    fig.text(0.5, 0.025, f'Bar = seed mean     Whisker = ±1 population SD     Dot = one training seed\n'
             f'Training return averaged over trailing {args.window:,}-step windows, sampled every {args.x_tick:,} steps.',
             ha='center', fontsize=9, color='#494949')
    fig.tight_layout(rect=(0, 0.075, 1, 0.955), h_pad=1.2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f'ppo_conditions_{env}.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results_root', type=Path, default=ROOT)
    parser.add_argument('--out_dir', type=Path, default=ROOT / 'plots')
    parser.add_argument('--envs', nargs='+', choices=ENVS, default=ENVS)
    parser.add_argument('--conditions', nargs='+', choices=MODS, default=list(MODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--N', type=int, default=STEPS, help='expected total steps per completed run')
    parser.add_argument('--window', type=int, default=100_000)
    parser.add_argument('--x_tick', type=int, default=10_000)
    args = parser.parse_args()
    if min(args.N, args.window, args.x_tick) < 1:
        parser.error('N, window and x_tick must be positive')
    produced = False
    for env in args.envs:
        values = collect(args, env)
        if any(len(v) for v in values.values()):
            plot(args, env, values)
            produced = True
    if not produced:
        parser.exit(1, 'No completed runs to plot.\n')


if __name__ == '__main__':
    main()

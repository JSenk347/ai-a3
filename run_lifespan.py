"""Lifespan sweep: does a costlier (shorter) life make learned traits become innate faster?

Runs baldwin (GA + learning) at lifespans 100 and 600 for seeds 0-4, 200 generations x 50 agents,
in parallel, then draws figures/lifespan_sweep/fig3b_lifespan_sweep.png. The lifespan-300 line
comes from the main run in results/main_50x200/, so nothing there is rerun or changed.

Run from the repo folder with: python run_lifespan.py
Results go to results/lifespan_sweep/. If it stops partway, run it again: finished runs are skipped.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import analysis
import experiment

LIFESPANS = [100, 600]
SEEDS = range(5)
SWEEP_DIR = Path('results') / 'lifespan_sweep'
FIGURE_DIR = Path('figures') / 'lifespan_sweep'
TRAIT = 'wall_avoidance'  # the trait the main run classed as Baldwin


def run_one(job):
    lifespan, seed, results_dir, overrides = job
    sys.stdout = open(os.devnull, 'w')  # 10 runs printing every generation is unreadable
    config = experiment.make_config('baldwin', seed, lifespan=lifespan, **overrides)
    return str(experiment.run(config, results_dir))


def run_sweep(results_dir=SWEEP_DIR, figure_dir=FIGURE_DIR, main_dir=experiment.RESULTS_DIR,
              lifespans=LIFESPANS, seeds=SEEDS, **overrides):
    """Run every missing (lifespan, seed) in parallel, then plot the sweep against the main run"""
    jobs = []
    for lifespan in lifespans:
        for seed in seeds:
            path = experiment.results_path('baldwin', seed, lifespan, results_dir)
            if path.exists():
                print(f'{path} already exists, skipping')
            else:
                jobs.append((lifespan, seed, results_dir, overrides))

    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    print(f'running {len(jobs)} runs on {workers} processes')
    with ProcessPoolExecutor(workers) as pool:
        for path in pool.map(run_one, jobs):
            print(f'saved {path}')

    sweep = analysis.load_lifespan_sweep(results_dir, default_dir=main_dir)
    Path(figure_dir).mkdir(parents=True, exist_ok=True)
    out = Path(figure_dir) / 'fig3b_lifespan_sweep.png'
    analysis.plot_lifespan_sweep(sweep, TRAIT, out)
    print(f'lifespans {list(sweep)}, seeds per lifespan {[len(r["fitness"]) for r in sweep.values()]}')
    print(f'saved {out}')
    return sweep


if __name__ == '__main__':
    run_sweep()

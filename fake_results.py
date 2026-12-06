"""Makes FAKE results files using experiment.save_results(), so analysis.py can be tested before real runs exist

Nothing here comes from the real agent or GA. The numbers are made up so that each kind of trait
shows up once, which lets us check that analysis.py labels them correctly.
Do not use these files for the abstract, and do not commit the folder this writes to.
"""

import argparse
from pathlib import Path

import numpy as np

import experiment
from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN

CONDITIONS = ['baldwin', 'ga_only', 'no_selection']
TRAIT_NAMES = ['hazard_avoidance', 'goal_attraction', 'down_right_bias', 'wall_avoidance', 'wall_following']
JITTERED_TRAITS = ['hazard_avoidance', 'goal_attraction', 'down_right_bias']
EXTRA_SWEEP_LIFESPANS = [100, 600]
GA_ONLY_DELAY = 4


def sigmoid(g, mid, width):
    """Smooth 0 to 1 step that is halfway at generation `mid`"""
    return 1.0 / (1.0 + np.exp(-(g - mid) / width))


def set_trait(genome_stack, trait, amount):
    """Add `amount` to the weights that make up a trait, so analysis.py reads back `amount`
    genome_stack has shape (agents, 4, 13) and is changed in place"""
    a = ACTIONS.index
    f = FEATURES.index

    if trait == 'hazard_avoidance':
        for d in ACTIONS:
            genome_stack[:, a(d), f(f'hazard_{d}')] -= amount
    elif trait == 'goal_attraction':
        for d in ('right', 'down'):
            genome_stack[:, a(d), f(f'goal_{d}')] += amount
    elif trait == 'wall_avoidance':
        for d in ACTIONS:
            genome_stack[:, a(d), f(f'wall_{d}')] -= amount
    elif trait == 'down_right_bias':
        for d in ('down', 'right'):
            genome_stack[:, a(d), f('bias')] += amount / 2
        for d in ('up', 'left'):
            genome_stack[:, a(d), f('bias')] -= amount / 2
    elif trait == 'wall_following':
        for d, wall in [('down', 'wall_right'), ('right', 'wall_down')]:
            genome_stack[:, a(d), f(wall)] += amount / 2
        for d, wall in [('up', 'wall_right'), ('left', 'wall_down')]:
            genome_stack[:, a(d), f(wall)] -= amount / 2


def trait_levels(condition, generation, jitter_by_trait, lifespan=LIFESPAN):
    """(birth level, end-of-life level) of every trait at one generation, before noise
    hazard_avoidance and goal_attraction are learned then absorbed (early and late),
    down_right_bias evolves without being learned, wall_avoidance is learned and never absorbed,
    wall_following does nothing"""
    life = lifespan / LIFESPAN
    delay = 0
    if condition == 'ga_only':
        delay = GA_ONLY_DELAY

    def evolved(trait, peak, mid, width):
        if condition == 'no_selection':
            return 0.0
        jitter = jitter_by_trait.get(trait, 0.0)
        return peak * sigmoid(generation, mid + delay + jitter, width)

    hazard = evolved('hazard_avoidance', 0.6, 12, 2.5)
    goal = evolved('goal_attraction', 0.5, 24, 3)
    bias = evolved('down_right_bias', 0.5, 15, 4)
    wall = evolved('wall_avoidance', 0.02, 15, 4)

    if condition == 'ga_only':
        hazard_learned = 0.0
        goal_learned = 0.0
        bias_learned = 0.0
        wall_learned = 0.0
    else:
        life_cap = min(life, 1.5)
        hazard_learned = 0.5 * life_cap * (1 - hazard / 0.6) + 0.05
        goal_learned = 0.4 * life_cap * (1 - goal / 0.5) + 0.04
        bias_learned = 0.01
        wall_learned = 0.4 * life_cap

    return {
        'hazard_avoidance': (hazard, hazard + hazard_learned),
        'goal_attraction': (goal, goal + goal_learned),
        'down_right_bias': (bias, bias + bias_learned),
        'wall_avoidance': (wall, wall + wall_learned),
        'wall_following': (0.0, 0.0),
    }


def make_seed_file(condition, seed, generations, pop_size, lifespan=LIFESPAN):
    """One fake run as a dict matching experiment.save_results() arguments"""
    rng = np.random.default_rng(1000 * seed + 7)
    life = lifespan / LIFESPAN

    jitter_by_trait = {}
    for name in JITTERED_TRAITS:
        jitter_by_trait[name] = rng.normal(0, 1.5)

    birth = np.zeros((generations, pop_size) + GENOME_SHAPE)
    end = np.zeros_like(birth)
    fitness = np.zeros((generations, pop_size))
    newborn = np.zeros((generations, pop_size))

    for g in range(generations):
        birth_g = rng.normal(0.0, 0.1, size=(pop_size,) + GENOME_SHAPE)
        if condition == 'ga_only':
            end_g = birth_g.copy()
        else:
            end_g = birth_g + rng.normal(0.0, 0.02, size=birth_g.shape)

        levels = trait_levels(condition, g, jitter_by_trait, lifespan)
        for trait in TRAIT_NAMES:
            birth_level, end_level = levels[trait]
            set_trait(birth_g, trait, birth_level)
            set_trait(end_g, trait, end_level)

        birth[g] = birth_g
        end[g] = end_g

        if condition == 'baldwin':
            fit_mean = (3 + 19 * sigmoid(g, 14, 6)) * life
            new_mean = (0.5 + 8 * sigmoid(g, 14, 6)) * life
        elif condition == 'ga_only':
            fit_mean = (1 + 8 * sigmoid(g, 18, 6)) * life
            new_mean = fit_mean
        else:
            fit_mean = 2.0 * life
            new_mean = 0.3 * life

        fitness[g] = fit_mean + rng.normal(0, 1.5, size=pop_size)
        newborn[g] = new_mean + rng.normal(0, 0.8, size=pop_size)

    config = experiment.make_config(
        condition,
        seed,
        generations=generations,
        pop_size=pop_size,
        lifespan=lifespan,
    )
    world_seeds = np.arange(generations, dtype=np.int64)

    return {
        'birth_weights': birth,
        'end_weights': end,
        'fitness': fitness,
        'newborn': newborn,
        'world_seeds': world_seeds,
        'config': config,
    }


def generate_fake_results(out_dir, n_seeds=10, generations=40, pop_size=30, include_sweep=True, base_seed=0):
    """Write a full fake set of results files into out_dir via experiment.save_results()"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for condition in CONDITIONS:
        for seed in range(base_seed, base_seed + n_seeds):
            path = out_dir / experiment.results_path(condition, seed, LIFESPAN).name
            data = make_seed_file(condition, seed, generations, pop_size, LIFESPAN)
            experiment.save_results(path, **data)
            paths.append(path)

    if include_sweep:
        for lifespan in EXTRA_SWEEP_LIFESPANS:
            for seed in range(base_seed, base_seed + n_seeds):
                path = out_dir / experiment.results_path('baldwin', seed, lifespan).name
                data = make_seed_file('baldwin', seed, generations, pop_size, lifespan)
                experiment.save_results(path, **data)
                paths.append(path)

    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Write fake results files for testing analysis.py')
    parser.add_argument('--out', default='fake_results_data')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--generations', type=int, default=40)
    parser.add_argument('--agents', type=int, default=30)
    parser.add_argument('--no-sweep', action='store_true')
    args = parser.parse_args()
    written = generate_fake_results(args.out, args.seeds, args.generations, args.agents, not args.no_sweep)
    print(f'Wrote {len(written)} fake results files to {args.out}')

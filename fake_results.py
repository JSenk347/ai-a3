"""Makes FAKE results files in the agreed format, so analysis.py can be tested before the real runs exist

Nothing here comes from the real agent or GA. The numbers are made up so that each kind of trait
shows up once, which lets us check that analysis.py labels them correctly.
Do not use these files for the abstract, and do not commit the folder this writes to.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN, WORLD_SETTINGS


def sigmoid(g, mid, width):
    """Smooth 0 to 1 step that is halfway at generation `mid`"""
    return 1.0 / (1.0 + np.exp(-(g - mid) / width))


def set_trait(genome_stack, trait, amount):
    """Add `amount` to the weights that make up a trait, so analysis.py reads back `amount`
    genome_stack has shape (agents, 4, 13) and is changed in place"""
    a, f = ACTIONS.index, FEATURES.index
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


def trait_levels(condition, g, jitter, lifespan=LIFESPAN):
    """(birth level, end-of-life level) of each trait at generation g, before noise"""
    life = lifespan / LIFESPAN
    slow = 4 if condition == 'ga_only' else 0   # evolution without learning is slower

    def evolved(peak, mid, width):
        if condition == 'learning_only':
            return 0.0
        return peak * sigmoid(g, mid + slow + jitter, width)

    levels = {}

    # hazard avoidance: learned first, then absorbed early
    birth = evolved(0.6, 12, 2.5)
    learned = 0.0 if condition == 'ga_only' else 0.5 * min(life, 1.5) * (1 - birth / 0.6) + 0.05
    levels['hazard_avoidance'] = (birth, birth + learned)

    # goal attraction: learned first, then absorbed later
    birth = evolved(0.5, 24, 3)
    learned = 0.0 if condition == 'ga_only' else 0.4 * min(life, 1.5) * (1 - birth / 0.5) + 0.04
    levels['goal_attraction'] = (birth, birth + learned)

    # down-right bias: evolves, but is not learned during a life
    birth = evolved(0.5, 15, 4)
    levels['down_right_bias'] = (birth, birth + (0.0 if condition == 'ga_only' else 0.01))

    # wall avoidance: learned every life, never makes it into the genome
    birth = evolved(0.02, 15, 4)
    learned = 0.0 if condition == 'ga_only' else 0.4 * min(life, 1.5)
    levels['wall_avoidance'] = (birth, birth + learned)

    # wall following: nothing happens
    levels['wall_following'] = (0.0, 0.0)
    return levels


def make_seed_file(condition, seed, generations, pop_size, lifespan=LIFESPAN):
    """One fake results file, as a dict of the arrays and values we save"""
    rng = np.random.default_rng(1000 * seed + 7)
    life = lifespan / LIFESPAN
    # each seed gets its own timing, so the bands across seeds are not zero
    jitter = {name: rng.normal(0, 1.5) for name in ['hazard_avoidance', 'goal_attraction', 'down_right_bias']}

    birth = np.zeros((generations, pop_size) + GENOME_SHAPE)
    final = np.zeros_like(birth)
    fitness = np.zeros((generations, pop_size))
    newborn = np.zeros((generations, pop_size))

    for g in range(generations):
        birth_g = rng.normal(0.0, 0.1, size=(pop_size,) + GENOME_SHAPE)   # noise on every weight
        final_g = birth_g + rng.normal(0.0, 0.02, size=birth_g.shape)     # a little extra change during life
        if condition == 'ga_only':
            final_g = birth_g.copy()                                      # no learning: end of life = birth

        for trait in ['hazard_avoidance', 'goal_attraction', 'down_right_bias', 'wall_avoidance', 'wall_following']:
            levels = trait_levels(condition, g, jitter.get(trait, 0.0), lifespan)
            birth_level, final_level = levels[trait]
            set_trait(birth_g, trait, birth_level)
            set_trait(final_g, trait, final_level)
        birth[g], final[g] = birth_g, final_g

        # fitness: GA + learning beats GA only, which beats learning with no selection
        if condition == 'ga_learning':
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

    config = dict(WORLD_SETTINGS, lifespan=lifespan, alpha=0.05, gamma=0.9, epsilon=0.1,
                  population_size=pop_size, generations=generations, mutation_size=0.1,
                  tournament_size=3, fake_data=True)
    return dict(birth_weights=birth, final_weights=final, fitness=fitness, newborn_score=newborn,
                condition=np.array(condition), seed=np.array(seed),
                actions=np.array(ACTIONS), features=np.array(FEATURES), config=np.array(json.dumps(config)))


def generate_fake_results(out_dir, n_seeds=10, generations=40, pop_size=30, include_sweep=True, base_seed=0):
    """Write a full fake set of results files into out_dir, and return the paths"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for condition in ['ga_learning', 'ga_only', 'learning_only']:
        for seed in range(base_seed, base_seed + n_seeds):
            path = out_dir / f'{condition}_seed{seed}.npz'
            np.savez_compressed(path, **make_seed_file(condition, seed, generations, pop_size))
            paths.append(path)
    if include_sweep:
        for lifespan in [100, 300, 600]:
            for seed in range(base_seed, base_seed + n_seeds):
                path = out_dir / f'ga_learning_life{lifespan}_seed{seed}.npz'
                np.savez_compressed(path, **make_seed_file('ga_learning', seed, generations, pop_size, lifespan))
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

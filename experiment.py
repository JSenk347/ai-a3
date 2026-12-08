"""Runs the evolution experiment and saves one results file per condition and seed.

Results format: one .npz file per run, at results/main_50x200/<condition>_seed<seed>.npz
(lifespan sweep runs: results/lifespan_sweep/<condition>_life<lifespan>_seed<seed>.npz)

    birth_weights  (generations, agents, 4, 13)  genome each agent was born with
    end_weights    (generations, agents, 4, 13)  agent.weights at the end of its life
    fitness        (generations, agents)         total reward over its lifetime
    newborn        (generations, agents)         total reward in the same worlds with learning off
    world_seeds    (generations,)                seed for random before each life; replays the maps
    actions        (4,)                          row order of the weights
    features       (13,)                         column order of the weights
    config         dict                          the settings that produced the file

The last two axes of the weights follow shared.ACTIONS and shared.FEATURES,
so shared.weight(results['birth_weights'], 'right', 'hazard_right') gives a
(generations, agents) table. Read files with load_results().
"""

import json
import random
from pathlib import Path

import numpy as np

import agent
import ga
from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN, WORLD_SETTINGS, make_world

RESULTS_DIR = Path('results') / 'main_50x200'

# the three conditions differ only in these two switches
CONDITIONS = {
    'baldwin': dict(learning=True, use_selection=True),        # GA + learning
    'ga_only': dict(learning=False, use_selection=True),       # evolution alone
    'no_selection': dict(learning=True, use_selection=False),  # learning + drift, no evolution
}

# about 5 min per baldwin run, about 2 h for all 30 runs on one laptop
# (the first pass at 25 agents x 100 generations is kept in results/pilot_25x100/)
DEFAULT_SETTINGS = dict(
    pop_size=50,
    generations=200,
    lifespan=LIFESPAN,
    tournament_size=3,   # GA settings match ga.next_generation's defaults
    mutation_rate=0.2,
    mutation_size=0.1,
    elitism=2,
)


def make_config(condition, seed, **overrides):
    """Return the full settings for one run, e.g. make_config('baldwin', 0, generations=3)"""
    if condition not in CONDITIONS:
        raise ValueError(f'unknown condition {condition!r}, choose from {list(CONDITIONS)}')
    unknown = set(overrides) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f'unknown settings {sorted(unknown)}, choose from {list(DEFAULT_SETTINGS)}')
    return {
        'condition': condition,
        'seed': seed,
        **CONDITIONS[condition], # ** is the dictionary unpacking operator
        **DEFAULT_SETTINGS,
        **overrides,
        'world': dict(WORLD_SETTINGS),  # recorded so each results file says which world made it
        'agent': dict(
            learning_rate=agent.LEARNING_RATE,
            discount_rate=agent.DISCOUNT_RATE,
            exploration_rate=agent.EXPLORATION_RATE,
        ),
        'newborn_worlds': 'same',  # newborn test replays the lifetime run's world seed
    }


def results_path(condition, seed, lifespan=LIFESPAN, results_dir=None):
    """Return where one run's results are saved; lifespan sweep runs get _life<N> in the name"""
    life = '' if lifespan == LIFESPAN else f'_life{lifespan}'
    return Path(results_dir or RESULTS_DIR) / f'{condition}{life}_seed{seed}.npz'


def save_results(path, birth_weights, end_weights, fitness, newborn, world_seeds, config):
    """Check the arrays match the agreed format, then save them with the config"""
    birth_weights = np.asarray(birth_weights, dtype=float)
    end_weights = np.asarray(end_weights, dtype=float)
    fitness = np.asarray(fitness, dtype=float)
    newborn = np.asarray(newborn, dtype=float)
    world_seeds = np.asarray(world_seeds, dtype=np.int64) # saved so that we can replay for demo purposes

    # fail here, not later in analysis.py, if the shapes are off
    if fitness.ndim != 2:
        raise ValueError(f'fitness must be (generations, agents), got {fitness.shape}')
    weights_shape = fitness.shape + GENOME_SHAPE
    if birth_weights.shape != weights_shape or end_weights.shape != weights_shape:
        raise ValueError(f'weights must be {weights_shape}, got {birth_weights.shape} and {end_weights.shape}')
    if newborn.shape != fitness.shape:
        raise ValueError(f'newborn must be {fitness.shape}, got {newborn.shape}')
    if world_seeds.shape != fitness.shape[:1]:
        raise ValueError(f'world_seeds must be ({fitness.shape[0]},), got {world_seeds.shape}')

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        birth_weights=birth_weights,
        end_weights=end_weights,
        fitness=fitness,
        newborn=newborn,
        world_seeds=world_seeds,
        actions=np.array(ACTIONS),    # row order of the weights
        features=np.array(FEATURES),  # column order of the weights
        config=json.dumps(config),  # stored as text so loading never needs pickle
    )


def load_results(path):
    """Return one results file as a dict of arrays, with config as a dict"""
    with np.load(path) as data:
        results = {key: data[key] for key in data.files}
    results['config'] = json.loads(results['config'].item())
    return results


def world_seed(seed, generation):
    """Seed for the maps of one generation: every agent in it faces the same worlds,
    and the same seed gives the same worlds in every condition"""
    return seed * 100_000 + generation


def live_once(genome, learning, config, generation_seed, index):
    """Run one life in the generation's worlds; return the agent after its life and its total reward"""
    random.seed(generation_seed)  # gridworld builds its maps with the global random
    learner = agent.Agent(genome, learning=learning, seed=[generation_seed, index])
    total = agent.live(learner, make_world(), config['lifespan'])
    return learner, total


def run(config, results_dir=None):
    """Evolve one population for config['generations'] and save the results; return the file path"""
    rng = np.random.default_rng(config['seed'])
    generations, pop_size = config['generations'], config['pop_size']

    birth_weights = np.empty((generations, pop_size) + GENOME_SHAPE)
    end_weights = np.empty_like(birth_weights)
    fitness = np.empty((generations, pop_size))
    newborn = np.empty_like(fitness)
    world_seeds = [world_seed(config['seed'], g) for g in range(generations)]

    population = ga.random_population(pop_size, rng=rng)
    for g in range(generations):
        for i, genome in enumerate(population):
            learner, fitness[g, i] = live_once(genome, config['learning'], config, world_seeds[g], i)
            birth_weights[g, i] = genome
            end_weights[g, i] = learner.weights
            if config['learning']:
                newborn[g, i] = live_once(genome, False, config, world_seeds[g], i)[1]
            else:
                newborn[g, i] = fitness[g, i]  # the lifetime run already was the newborn run

        # breed from birth genomes, never learned weights: passing those on would be Lamarckian
        population = ga.next_generation(
            population,
            fitness[g],
            tournament_size=config['tournament_size'],
            mutation_rate=config['mutation_rate'],
            mutation_size=config['mutation_size'],
            elitism=config['elitism'],
            use_selection=config['use_selection'],
            rng=rng,
        )
        print(f"{config['condition']} seed {config['seed']} gen {g}: "
              f"mean fitness {fitness[g].mean():.2f}, mean newborn {newborn[g].mean():.2f}")

    path = results_path(config['condition'], config['seed'], config['lifespan'], results_dir)
    save_results(path, birth_weights, end_weights, fitness, newborn, world_seeds, config)
    return path


def run_jobs(jobs):
    """Run each (condition, seed) with the default settings, skipping runs already saved,
    so a crashed or interrupted batch can be restarted without redoing finished runs"""
    for condition, seed in jobs:
        config = make_config(condition, seed)
        path = results_path(condition, seed, config['lifespan'])
        if path.exists():
            print(f'{path} already exists, skipping')
            continue
        run(config)
        print(f'saved {path}')

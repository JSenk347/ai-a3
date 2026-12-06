"""Runs the evolution experiment and saves one results file per condition and seed.

Results format: one .npz file per run, at results/<condition>_seed<seed>.npz
(lifespan sweep runs: results/<condition>_life<lifespan>_seed<seed>.npz)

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
from pathlib import Path

import numpy as np

import agent
from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN, WORLD_SETTINGS

RESULTS_DIR = Path('results')

# the three conditions differ only in these two switches
CONDITIONS = {
    'baldwin': dict(learning=True, use_selection=True),        # GA + learning
    'ga_only': dict(learning=False, use_selection=True),       # evolution alone
    'no_selection': dict(learning=True, use_selection=False),  # learning + drift, no evolution
}

# shortcut: pop_size and generations are placeholders until the team agrees on a time budget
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


def results_path(condition, seed, lifespan=LIFESPAN):
    """Return where one run's results are saved; lifespan sweep runs get _life<N> in the name"""
    life = '' if lifespan == LIFESPAN else f'_life{lifespan}'
    return RESULTS_DIR / f'{condition}{life}_seed{seed}.npz'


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

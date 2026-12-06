"""Runs the evolution experiment and saves one results file per condition and seed.

Results format: one .npz file per run, at results/<condition>_seed<seed>.npz

    birth_weights  (generations, agents, 4, 13)  genome each agent was born with
    end_weights    (generations, agents, 4, 13)  agent.weights at the end of its life
    fitness        (generations, agents)         total reward over its lifetime
    newborn        (generations, agents)         total reward in the same worlds with learning off
    config         dict                          the settings that produced the file

The last two axes of the weights follow shared.ACTIONS and shared.FEATURES,
so shared.weight(results['birth_weights'], 'right', 'hazard_right') gives a
(generations, agents) table. Read files with load_results().
"""

import json
from pathlib import Path

import numpy as np

from shared import GENOME_SHAPE

RESULTS_DIR = Path('results')


def results_path(condition, seed):
    """Return where the results file for one condition and seed is saved"""
    return RESULTS_DIR / f'{condition}_seed{seed}.npz'


def save_results(path, birth_weights, end_weights, fitness, newborn, config):
    """Check the arrays match the agreed format, then save them with the config"""
    birth_weights = np.asarray(birth_weights, dtype=float)
    end_weights = np.asarray(end_weights, dtype=float)
    fitness = np.asarray(fitness, dtype=float)
    newborn = np.asarray(newborn, dtype=float)

    # fail here, not later in analysis.py, if the shapes are off
    if fitness.ndim != 2:
        raise ValueError(f'fitness must be (generations, agents), got {fitness.shape}')
    weights_shape = fitness.shape + GENOME_SHAPE
    if birth_weights.shape != weights_shape or end_weights.shape != weights_shape:
        raise ValueError(f'weights must be {weights_shape}, got {birth_weights.shape} and {end_weights.shape}')
    if newborn.shape != fitness.shape:
        raise ValueError(f'newborn must be {fitness.shape}, got {newborn.shape}')

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        birth_weights=birth_weights,
        end_weights=end_weights,
        fitness=fitness,
        newborn=newborn,
        config=json.dumps(config),  # stored as text so loading never needs pickle
    )


def load_results(path):
    """Return one results file as a dict of arrays, with config as a dict"""
    with np.load(path) as data:
        results = {key: data[key] for key in data.files}
    results['config'] = json.loads(results['config'].item())
    return results

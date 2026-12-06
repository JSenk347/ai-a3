"""Standalone tests for the results format in experiment.py"""

import tempfile
from pathlib import Path

import numpy as np

from experiment import load_results, save_results
from shared import GENOME_SHAPE

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    gens, agents = 3, 4
    birth = rng.normal(size=(gens, agents) + GENOME_SHAPE)
    end = rng.normal(size=(gens, agents) + GENOME_SHAPE)
    fitness = rng.integers(-5, 5, size=(gens, agents))
    newborn = rng.integers(-5, 5, size=(gens, agents))
    config = {'condition': 'baldwin', 'seed': 0}

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'baldwin_seed0.npz'

        # saving then loading should give back exactly what went in
        save_results(path, birth, end, fitness, newborn, config)
        results = load_results(path)
        assert np.array_equal(results['birth_weights'], birth)
        assert np.array_equal(results['end_weights'], end)
        assert np.array_equal(results['fitness'], fitness)
        assert np.array_equal(results['newborn'], newborn)
        assert results['config'] == config
        print('Round trip    -> ok')

        # a wrong shape should be refused instead of saved
        try:
            save_results(path, birth[:, :, :2], end, fitness, newborn, config)
        except ValueError:
            print('Bad shape     -> refused')
        else:
            raise AssertionError('save_results accepted weights of the wrong shape')

    print('All experiment tests passed!')

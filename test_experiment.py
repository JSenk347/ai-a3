"""Standalone tests for the results format in experiment.py"""

import tempfile
from pathlib import Path

import numpy as np

from experiment import load_results, make_config, results_path, save_results
from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    gens, agents = 3, 4
    birth = rng.normal(size=(gens, agents) + GENOME_SHAPE)
    end = rng.normal(size=(gens, agents) + GENOME_SHAPE)
    fitness = rng.integers(-5, 5, size=(gens, agents))
    newborn = rng.integers(-5, 5, size=(gens, agents))
    world_seeds = np.arange(gens)
    config = make_config('baldwin', 0, generations=gens, pop_size=agents)

    # each condition sets the two switches, and overrides win over defaults
    assert make_config('ga_only', 1)['learning'] is False
    assert make_config('no_selection', 1)['use_selection'] is False
    assert config['generations'] == gens and config['seed'] == 0
    for bad in (lambda: make_config('typo', 0), lambda: make_config('baldwin', 0, generatons=3)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError('make_config accepted a bad condition or setting name')
    assert config['newborn_worlds'] == 'same' and 'learning_rate' in config['agent']
    print('Config        -> ok')

    # only lifespan sweep runs get _life<N> in the file name
    assert results_path('baldwin', 0).name == 'baldwin_seed0.npz'
    assert results_path('baldwin', 0, LIFESPAN).name == 'baldwin_seed0.npz'
    assert results_path('baldwin', 0, 150).name == 'baldwin_life150_seed0.npz'
    print('File names    -> ok')

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'baldwin_seed0.npz'

        # saving then loading should give back exactly what went in
        save_results(path, birth, end, fitness, newborn, world_seeds, config)
        results = load_results(path)
        assert np.array_equal(results['birth_weights'], birth)
        assert np.array_equal(results['end_weights'], end)
        assert np.array_equal(results['fitness'], fitness)
        assert np.array_equal(results['newborn'], newborn)
        assert np.array_equal(results['world_seeds'], world_seeds)
        assert results['actions'].tolist() == ACTIONS
        assert results['features'].tolist() == FEATURES
        assert results['config'] == config
        print('Round trip    -> ok')

        # a wrong shape should be refused instead of saved
        try:
            save_results(path, birth[:, :, :2], end, fitness, newborn, world_seeds, config)
        except ValueError:
            print('Bad shape     -> refused')
        else:
            raise AssertionError('save_results accepted weights of the wrong shape')

    print('All experiment tests passed!')

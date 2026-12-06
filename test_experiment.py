"""Standalone tests for experiment.py: config, results format, and tiny real runs"""

import tempfile
from pathlib import Path

import numpy as np

import experiment
import ga
from experiment import load_results, make_config, results_path, save_results
from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN

GENS, AGENTS = 3, 4
TINY_RUN = dict(generations=3, pop_size=6, lifespan=50)


def fake_results(rng):
    """Return random arrays in the results format, plus a matching config"""
    return dict(
        birth_weights=rng.normal(size=(GENS, AGENTS) + GENOME_SHAPE),
        end_weights=rng.normal(size=(GENS, AGENTS) + GENOME_SHAPE),
        fitness=rng.integers(-5, 5, size=(GENS, AGENTS)),
        newborn=rng.integers(-5, 5, size=(GENS, AGENTS)),
        world_seeds=np.arange(GENS),
        config=make_config('baldwin', 0, generations=GENS, pop_size=AGENTS),
    )


def expect_value_error(action, message):
    """Fail with message unless action() raises ValueError"""
    try:
        action()
    except ValueError:
        return
    raise AssertionError(message)


def test_config():
    """Each condition sets its two switches, overrides win, and bad names are refused"""
    config = make_config('baldwin', 0, generations=GENS)
    assert make_config('ga_only', 1)['learning'] is False
    assert make_config('no_selection', 1)['use_selection'] is False
    assert config['generations'] == GENS and config['seed'] == 0
    assert config['newborn_worlds'] == 'same' and 'learning_rate' in config['agent']
    expect_value_error(lambda: make_config('typo', 0), 'accepted an unknown condition')
    expect_value_error(lambda: make_config('baldwin', 0, generatons=3), 'accepted a misspelled setting')
    print('Config        -> ok')


def test_file_names():
    """Only lifespan sweep runs get _life<N> in the file name"""
    assert results_path('baldwin', 0).name == 'baldwin_seed0.npz'
    assert results_path('baldwin', 0, LIFESPAN).name == 'baldwin_seed0.npz'
    assert results_path('baldwin', 0, 150).name == 'baldwin_life150_seed0.npz'
    print('File names    -> ok')


def test_round_trip(folder):
    """Saving then loading gives back exactly what went in"""
    data = fake_results(np.random.default_rng(0))
    path = folder / 'baldwin_seed0.npz'
    save_results(path, **data)
    results = load_results(path)

    for key in ['birth_weights', 'end_weights', 'fitness', 'newborn', 'world_seeds']:
        assert np.array_equal(results[key], data[key]), f'{key} changed on the way through'
    assert results['actions'].tolist() == ACTIONS
    assert results['features'].tolist() == FEATURES
    assert results['config'] == data['config']
    print('Round trip    -> ok')


def test_bad_shape_refused(folder):
    """Weights of the wrong shape are refused instead of saved"""
    data = fake_results(np.random.default_rng(0))
    data['birth_weights'] = data['birth_weights'][:, :, :2]
    expect_value_error(lambda: save_results(folder / 'bad.npz', **data), 'saved weights of the wrong shape')
    print('Bad shape     -> refused')


def tiny_runs():
    """Run every condition briefly and return {condition: loaded results}"""
    runs = {}
    for condition in experiment.CONDITIONS:
        runs[condition] = load_results(experiment.run(make_config(condition, 0, **TINY_RUN)))
        assert runs[condition]['fitness'].shape == (TINY_RUN['generations'], TINY_RUN['pop_size'])
    return runs


def test_learning_switch(runs):
    """Learning changes weights; with learning off, end equals birth and newborn equals fitness"""
    baldwin, ga_only = runs['baldwin'], runs['ga_only']
    assert not np.array_equal(baldwin['end_weights'], baldwin['birth_weights'])
    assert np.array_equal(ga_only['end_weights'], ga_only['birth_weights'])
    assert np.array_equal(ga_only['newborn'], ga_only['fitness'])
    print('Learning on/off -> ok')


def test_elites_are_birth_genomes(runs):
    """Elites carry over as birth genomes, never learned weights (no Lamarckian inheritance)"""
    run = runs['baldwin']
    next_gen = run['birth_weights'][1]
    elites = ga.get_elites(list(run['birth_weights'][0]), run['fitness'][0], 2)  # same tie-break as the GA
    for elite in elites:
        assert any(np.array_equal(elite, child) for child in next_gen), 'an elite went missing'
    for learned in run['end_weights'][0]:
        assert not any(np.array_equal(learned, child) for child in next_gen), 'learned weights were inherited'
    print('Elites        -> ok')


def test_reproducible(runs):
    """The same config gives the same results"""
    again = load_results(experiment.run(make_config('baldwin', 0, **TINY_RUN)))
    assert np.array_equal(again['fitness'], runs['baldwin']['fitness'])
    assert np.array_equal(again['end_weights'], runs['baldwin']['end_weights'])
    print('Reproducible  -> ok')


def test_run_scripts_cover_every_run():
    """The four run scripts together run each condition x seed 0-9 exactly once"""
    import run_darren, run_jordan, run_joseph, run_mussa
    jobs = run_darren.JOBS + run_jordan.JOBS + run_joseph.JOBS + run_mussa.JOBS
    expected = [(condition, seed) for condition in experiment.CONDITIONS for seed in range(10)]
    assert sorted(jobs) == sorted(expected), 'a run is missing or assigned twice'
    print('Run scripts   -> ok')


def test_run_jobs_skips_finished(folder):
    """run_jobs leaves an existing results file alone instead of redoing the run"""
    path = experiment.results_path('baldwin', 99)
    path.write_text('already done')
    experiment.run_jobs([('baldwin', 99)])
    assert path.read_text() == 'already done'
    print('Skip finished -> ok')


if __name__ == '__main__':
    test_config()
    test_file_names()
    test_run_scripts_cover_every_run()

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        test_round_trip(folder)
        test_bad_shape_refused(folder)

        experiment.RESULTS_DIR = folder  # keep tiny runs out of the real results folder
        runs = tiny_runs()
        test_learning_switch(runs)
        test_elites_are_birth_genomes(runs)
        test_reproducible(runs)
        test_run_jobs_skips_finished(folder)

    print('All experiment tests passed!')

"""Standalone tests for analysis.py, using hand-made genomes and fake results files"""

import json
import tempfile
from pathlib import Path

import numpy as np

import analysis
import experiment
import fake_results
from shared import ACTIONS, FEATURES, GENOME_SHAPE


def blank():
    return np.zeros(GENOME_SHAPE)


def put(genome, action, feature, value):
    genome[ACTIONS.index(action), FEATURES.index(feature)] = value


def test_traits():
    """Each trait should read back exactly the weights it is defined on, and nothing else"""
    g = blank()
    for d in ACTIONS:
        put(g, d, f'hazard_{d}', -1.0)
    assert analysis.compute_trait(g, 'hazard_avoidance') == 1.0
    put(g, 'right', 'hazard_up', -9.0)
    assert analysis.compute_trait(g, 'hazard_avoidance') == 1.0, "another action's sensor must not count"

    g = blank()
    put(g, 'right', 'goal_right', 1.0)
    put(g, 'down', 'goal_down', 1.0)
    assert analysis.compute_trait(g, 'goal_attraction') == 1.0
    put(g, 'up', 'goal_up', 5.0)
    put(g, 'left', 'goal_left', 5.0)
    assert analysis.compute_trait(g, 'goal_attraction') == 1.0, 'goal_up and goal_left can never fire'

    g = blank()
    for d in ACTIONS:
        put(g, d, f'wall_{d}', -0.5)
    assert analysis.compute_trait(g, 'wall_avoidance') == 0.5

    g = blank()
    put(g, 'down', 'bias', 0.5)
    put(g, 'right', 'bias', 0.5)
    put(g, 'up', 'bias', -0.5)
    put(g, 'left', 'bias', -0.5)
    assert analysis.compute_trait(g, 'down_right_bias') == 1.0

    g = blank()
    put(g, 'down', 'wall_right', 0.5)
    put(g, 'right', 'wall_down', 0.5)
    put(g, 'up', 'wall_right', -0.5)
    put(g, 'left', 'wall_down', -0.5)
    assert analysis.compute_trait(g, 'wall_following') == 1.0

    for name, value in analysis.compute_all_traits(blank()).items():
        assert value == 0.0, name

    many = np.zeros((2, 3, 4) + GENOME_SHAPE)
    many[1, 2, 3] = g
    result = analysis.compute_trait(many, 'wall_following')
    assert result.shape == (2, 3, 4)
    assert result[1, 2, 3] == 1.0
    assert result.sum() == 1.0
    print('Traits        -> every trait reads back the weights it is defined on')


def test_summarize_seeds():
    stats = analysis.summarize_seeds(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert np.allclose(stats['mean'], [2.0, 3.0])
    assert np.allclose(stats['sd'], [np.sqrt(2), np.sqrt(2)])
    assert np.allclose(stats['sem'], stats['sd'] / np.sqrt(2))

    one = analysis.summarize_seeds(np.array([[1.0, 2.0]]))
    assert np.all(one['sd'] == 0)
    assert one['n_seeds'] == 1
    print('Seed stats    -> mean, sd and sem are right, one seed gives sd 0')


def test_loader_reorders(tmp):
    """A file saved by experiment.py or with permuted axes should load in shared.py order"""
    data = fake_results.make_seed_file('baldwin', seed=3, generations=3, pop_size=4)
    normal_path = tmp / 'baldwin_seed3_normal.npz'
    experiment.save_results(normal_path, **data)

    loaded_normal = analysis.load_seed_file(normal_path)
    assert np.allclose(loaded_normal['birth'], data['birth_weights'])
    assert np.allclose(loaded_normal['final'], data['end_weights'])
    assert loaded_normal['seed'] == 3
    assert loaded_normal['condition'] == 'baldwin'

    action_order = [2, 0, 3, 1]
    feature_order = list(np.random.default_rng(0).permutation(len(FEATURES)))
    scrambled_path = tmp / 'baldwin_seed3.npz'
    np.savez_compressed(
        scrambled_path,
        birth_weights=data['birth_weights'][..., action_order, :][..., feature_order],
        end_weights=data['end_weights'][..., action_order, :][..., feature_order],
        fitness=data['fitness'],
        newborn=data['newborn'],
        world_seeds=data['world_seeds'],
        actions=np.array([ACTIONS[i] for i in action_order]),
        features=np.array([FEATURES[i] for i in feature_order]),
        config=json.dumps(data['config']),
    )

    loaded = analysis.load_seed_file(scrambled_path)
    assert np.allclose(loaded['birth'], data['birth_weights'])
    assert np.allclose(loaded['final'], data['end_weights'])

    bad_path = tmp / 'baldwin_seed4.npz'
    np.savez_compressed(
        bad_path,
        birth_weights=data['birth_weights'],
        end_weights=data['end_weights'],
        fitness=data['fitness'],
        newborn=data['newborn'],
        world_seeds=data['world_seeds'],
        actions=np.array(ACTIONS),
        features=np.array(['nonsense'] * len(FEATURES)),
        config=json.dumps(data['config']),
    )
    try:
        analysis.load_seed_file(bad_path)
        raise AssertionError('unknown feature names should raise ValueError')
    except ValueError:
        pass
    print('Loader        -> experiment.py files and permuted axes load cleanly, bad names rejected')


def test_smoke_one_seed():
    """One seed (no spread) and few generations should still run and give no NaNs"""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / 'results'
        figures = Path(folder) / 'figures'
        fake_results.generate_fake_results(results, n_seeds=1, generations=6, pop_size=5, include_sweep=False)
        _, rows = analysis.make_all_outputs(results, figures, verbose=False)

        for row in rows:
            for key, value in row.items():
                assert not (isinstance(value, float) and np.isnan(value)), (row['trait'], key)

        assert (figures / 'fig1_fitness.png').stat().st_size > 0
        assert not (figures / 'fig3b_lifespan_sweep.png').exists()
    print('One seed      -> runs with no NaNs and no sweep figure')


def test_full_synthetic_run():
    """Five seeds of fake data: every kind of trait should get the label it was built to have"""
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / 'results'
        figures = Path(folder) / 'figures'
        fake_results.generate_fake_results(results, n_seeds=5, generations=40, pop_size=20)
        _, rows = analysis.make_all_outputs(results, figures, verbose=False)

        sweep = analysis.load_lifespan_sweep(results)
        assert list(sweep) == [100, 300, 600], list(sweep)

        by_trait = {row['trait']: row for row in rows}
        assert by_trait['hazard_avoidance']['classification'] == analysis.BALDWIN
        assert by_trait['goal_attraction']['classification'] == analysis.BALDWIN
        assert by_trait['down_right_bias']['classification'] == analysis.PURELY_EVOLVED
        assert by_trait['wall_avoidance']['classification'] == analysis.LEARNED_ONLY
        assert by_trait['wall_following']['classification'] == analysis.NO_EFFECT

        assert by_trait['hazard_avoidance']['gen_onset'] < by_trait['goal_attraction']['gen_onset']
        order = [row['trait'] for row in rows]
        assert order.index('hazard_avoidance') < order.index('goal_attraction')
        assert order[-1] == 'wall_following'
        assert order[-2] == 'wall_avoidance'

        expected_files = [
            'fig1_fitness.png',
            'fig2_baldwin_trait.png',
            'fig3_newborn_score.png',
            'fig3b_lifespan_sweep.png',
            'fig4_trait_absorption_order.png',
            'trait_summary.csv',
        ]
        for name in expected_files:
            assert (figures / name).stat().st_size > 0, name

        table = analysis.format_absorption_table(rows)
        assert 'Hazard avoidance' in table
        assert analysis.BALDWIN in table
    print('Full run      -> traits labelled and ordered as built, sweep [100, 300, 600] and all figures written')


if __name__ == '__main__':
    test_traits()
    test_summarize_seeds()
    with tempfile.TemporaryDirectory() as folder:
        test_loader_reorders(Path(folder))
    test_smoke_one_seed()
    test_full_synthetic_run()
    print('All analysis tests passed!')

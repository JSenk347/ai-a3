"""Reads the saved results files, measures traits, and makes the figures

Only reads files written by experiment.py (see 'A3 results format' notes), it never runs the agent or the GA.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np

from shared import ACTIONS, FEATURES, GENOME_SHAPE, weight


CONDITIONS = ['ga_learning', 'ga_only', 'learning_only']

CONDITION_LABELS = {
    'ga_learning': 'GA + learning',
    'ga_only': 'GA only',
    'learning_only': 'Learning only (no selection)',
}

# colourblind-friendly palette (Okabe-Ito)
CONDITION_COLORS = {
    'ga_learning': '#0072B2',
    'ga_only': '#E69F00',
    'learning_only': '#009E73',
}
BIRTH_COLOR = '#0072B2'
END_OF_LIFE_COLOR = '#D55E00'

EARLY_GENERATIONS = 3   # generations 0, 1, 2 count as "early"
LATE_GENERATIONS = 5    # the last 5 generations count as "late"
MIN_EFFECT = 0.08       # smallest trait change (in weight units) we call real


# ---------------------------------------------------------------------------
# Traits. Each one turns weights of shape (..., 4, 13) into numbers of shape (...)
# Positive always means "the helpful direction", so all traits read the same way.
# ---------------------------------------------------------------------------

def _mean_over(weights, pairs):
    """Average the weight(action, feature) of every (action, feature) pair"""
    return np.mean([weight(weights, action, feature) for action, feature in pairs], axis=0)


def hazard_avoidance(w):
    """Negative weight on moving toward a hazard, sign flipped so higher = avoids more"""
    return -_mean_over(w, [(d, f'hazard_{d}') for d in ACTIONS])


def goal_attraction(w):
    """Positive weight on moving toward a goal that is sensed
    The goal is always the bottom-right cell, so it can only ever be seen
    to the right or below. goal_up and goal_left are never 1, so they are left out."""
    return _mean_over(w, [(d, f'goal_{d}') for d in ('right', 'down')])


def wall_avoidance(w):
    """Negative weight on moving into a wall, sign flipped so higher = avoids more"""
    return -_mean_over(w, [(d, f'wall_{d}') for d in ACTIONS])


def down_right_bias(w):
    """Bias weight for down and right minus the bias weight for up and left"""
    toward = _mean_over(w, [('down', 'bias'), ('right', 'bias')])
    away = _mean_over(w, [('up', 'bias'), ('left', 'bias')])
    return toward - away


def wall_following(w):
    """Slide along a wall: go down when a wall is to the right, right when a wall is below
    (minus the same weights for the opposite moves)"""
    along = _mean_over(w, [('down', 'wall_right'), ('right', 'wall_down')])
    against = _mean_over(w, [('up', 'wall_right'), ('left', 'wall_down')])
    return along - against


TRAITS = {
    'hazard_avoidance': hazard_avoidance,
    'goal_attraction': goal_attraction,
    'wall_avoidance': wall_avoidance,
    'down_right_bias': down_right_bias,
    'wall_following': wall_following,
}

TRAIT_LABELS = {
    'hazard_avoidance': 'Hazard avoidance',
    'goal_attraction': 'Goal attraction',
    'wall_avoidance': 'Wall avoidance',
    'down_right_bias': 'Down-right bias',
    'wall_following': 'Wall following',
}


def compute_trait(weights, trait_name):
    """One trait for every genome in a (..., 4, 13) array"""
    return TRAITS[trait_name](np.asarray(weights, dtype=float))


def compute_all_traits(weights):
    """Every trait, as a dict of name -> array of shape (...)"""
    return {name: compute_trait(weights, name) for name in TRAITS}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _reorder(array, saved_names, wanted_names, axis, what):
    """Reorder one axis of the weights so its order matches shared.py"""
    saved_names = [str(n) for n in saved_names]
    if saved_names == list(wanted_names):
        return array
    missing = [n for n in wanted_names if n not in saved_names]
    if missing:
        raise ValueError(f'results file is missing {what}: {missing}')
    order = [saved_names.index(n) for n in wanted_names]
    return np.take(array, order, axis=axis)


def load_seed_file(path):
    """Read one results file and check that it has the agreed shapes"""
    with np.load(path, allow_pickle=False) as data:
        birth = np.array(data['birth_weights'], dtype=float)
        if 'final_weights' in data.files:
            final = np.array(data['final_weights'], dtype=float)
        else:
            final = birth.copy()  # ga_only: nothing is learned
        fitness = np.array(data['fitness'], dtype=float)
        newborn = np.array(data['newborn_score'], dtype=float)
        condition = str(data['condition']) if 'condition' in data.files else ''
        seed = int(data['seed']) if 'seed' in data.files else -1
        config = json.loads(str(data['config'])) if 'config' in data.files else {}
        saved_actions = data['actions'] if 'actions' in data.files else None
        saved_features = data['features'] if 'features' in data.files else None

    generations, agents = fitness.shape
    expected = (generations, agents) + GENOME_SHAPE
    for name, array in [('birth_weights', birth), ('final_weights', final)]:
        if array.shape != expected:
            raise ValueError(f'{path}: {name} has shape {array.shape}, expected {expected}')
    if newborn.shape != fitness.shape:
        raise ValueError(f'{path}: newborn_score shape {newborn.shape} != fitness shape {fitness.shape}')

    # if the file stored a different row/column order, line it up with shared.py
    if saved_actions is not None:
        birth = _reorder(birth, saved_actions, ACTIONS, axis=-2, what='actions')
        final = _reorder(final, saved_actions, ACTIONS, axis=-2, what='actions')
    if saved_features is not None:
        birth = _reorder(birth, saved_features, FEATURES, axis=-1, what='features')
        final = _reorder(final, saved_features, FEATURES, axis=-1, what='features')

    return dict(birth=birth, final=final, fitness=fitness, newborn=newborn,
                condition=condition, seed=seed, config=config)


def _stack(files):
    """Stack a list of (seed, file contents) into arrays with a leading seed axis"""
    files = sorted(files, key=lambda item: item[0])
    shapes = {item[1]['fitness'].shape for item in files}
    if len(shapes) != 1:
        raise ValueError(f'seeds disagree on (generations, agents): {sorted(shapes)}')
    return dict(
        birth=np.stack([d['birth'] for _, d in files]),        # (S, G, A, 4, 13)
        final=np.stack([d['final'] for _, d in files]),        # (S, G, A, 4, 13)
        fitness=np.stack([d['fitness'] for _, d in files]),    # (S, G, A)
        newborn=np.stack([d['newborn'] for _, d in files]),    # (S, G, A)
        seeds=[seed for seed, _ in files],
        configs=[d['config'] for _, d in files],
    )


def load_condition_runs(results_dir):
    """Load results/<condition>_seed<N>.npz for every condition that has files"""
    pattern = re.compile(r'^(' + '|'.join(CONDITIONS) + r')_seed(\d+)\.npz$')
    found = {}
    for path in sorted(Path(results_dir).glob('*.npz')):
        match = pattern.match(path.name)
        if match:
            found.setdefault(match.group(1), []).append((int(match.group(2)), load_seed_file(path)))
    return {c: _stack(found[c]) for c in CONDITIONS if c in found}


def load_lifespan_sweep(results_dir, condition='ga_learning'):
    """Load results/<condition>_life<L>_seed<N>.npz, returns {lifespan: stacked run}"""
    pattern = re.compile(r'^' + condition + r'_life(\d+)_seed(\d+)\.npz$')
    found = {}
    for path in sorted(Path(results_dir).glob('*.npz')):
        match = pattern.match(path.name)
        if match:
            found.setdefault(int(match.group(1)), []).append((int(match.group(2)), load_seed_file(path)))
    return {life: _stack(found[life]) for life in sorted(found)}


# ---------------------------------------------------------------------------
# Statistics across seeds
# ---------------------------------------------------------------------------

def summarize_seeds(per_seed_curves, band='sd'):
    """Mean and spread across seeds. Input has shape (seeds, generations)"""
    curves = np.asarray(per_seed_curves, dtype=float)
    n_seeds = curves.shape[0]
    sd = curves.std(axis=0, ddof=1) if n_seeds > 1 else np.zeros(curves.shape[1:])
    sem = sd / np.sqrt(n_seeds)
    return dict(mean=curves.mean(axis=0), sd=sd, sem=sem,
                band=sem if band == 'sem' else sd, n_seeds=n_seeds)


def _per_seed(array):
    """Average over the agents in each generation: (S, G, A) -> (S, G)"""
    return array.mean(axis=2)


def trait_curves(run, trait_name):
    """Per-seed, per-generation trait curves for birth and end of life, each (S, G)"""
    birth = _per_seed(compute_trait(run['birth'], trait_name))
    end_of_life = _per_seed(compute_trait(run['final'], trait_name))
    return birth, end_of_life


def _mean_sd(values):
    """Mean and sd (across seeds) of a 1-D array of per-seed numbers"""
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return float(values.mean()), sd


# ---------------------------------------------------------------------------
# Which traits get absorbed, and in what order
# ---------------------------------------------------------------------------

BALDWIN = 'Baldwin (learned then absorbed)'
PURELY_EVOLVED = 'Purely evolved'
LEARNED_ONLY = 'Learned only (not absorbed)'
NO_EFFECT = 'No clear effect'


def _first_sustained(curve, bound, hold=3):
    """First generation where the curve is at/above bound and stays there for `hold` generations"""
    for g in range(len(curve)):
        window = curve[g:g + min(hold, len(curve) - g)]
        if np.all(window >= bound):
            return g
    return None


def analyze_trait_absorption(runs, min_effect=MIN_EFFECT):
    """For each trait: is it learned early, is it in the genome late, and when did it get there"""
    if 'ga_learning' not in runs:
        raise ValueError('need ga_learning results to look for the Baldwin effect')
    main = runs['ga_learning']
    n_gen = main['fitness'].shape[1]
    early = slice(0, min(EARLY_GENERATIONS, n_gen))
    late = slice(n_gen - min(LATE_GENERATIONS, n_gen), n_gen)

    rows = []
    for name in TRAITS:
        birth, eol = trait_curves(main, name)   # each (S, G)
        learned = eol - birth                   # what one life added to the genome's weights

        learned_early = _mean_sd(learned[:, early].mean(axis=1))
        birth_early = _mean_sd(birth[:, early].mean(axis=1))
        eol_early = _mean_sd(eol[:, early].mean(axis=1))
        birth_late = _mean_sd(birth[:, late].mean(axis=1))
        eol_late = _mean_sd(eol[:, late].mean(axis=1))

        ga_only_late = None
        if 'ga_only' in runs:
            only_birth, _ = trait_curves(runs['ga_only'], name)
            ga_only_late = _mean_sd(only_birth[:, late].mean(axis=1))

        # random drift: how far the trait wanders with no selection at all
        drift_bound = min_effect
        control_late = None
        if 'learning_only' in runs:
            control_birth, _ = trait_curves(runs['learning_only'], name)
            control_stats = summarize_seeds(control_birth)
            drift_bound = max(min_effect, control_stats['mean'].max() + 2 * control_stats['sd'].max())
            control_late = _mean_sd(control_birth[:, late].mean(axis=1))

        is_learned = learned_early[0] >= min_effect
        is_absorbed = birth_late[0] >= drift_bound

        if is_learned and is_absorbed:
            classification = BALDWIN
        elif is_absorbed:
            classification = PURELY_EVOLVED
        elif is_learned:
            classification = LEARNED_ONLY
        else:
            classification = NO_EFFECT

        gen_onset = gen_half_max = innate_share = None
        if is_absorbed:
            birth_mean = birth.mean(axis=0)
            gen_onset = _first_sustained(birth_mean, drift_bound)
            above_half = np.flatnonzero(birth_mean >= 0.5 * birth_late[0])
            gen_half_max = int(above_half[0]) if len(above_half) else None
        if eol_late[0] > 1e-6:
            innate_share = birth_late[0] / eol_late[0]

        rows.append(dict(
            trait=name, label=TRAIT_LABELS[name], classification=classification,
            learned_early=learned_early[0], learned_early_sd=learned_early[1],
            birth_early=birth_early[0], eol_early=eol_early[0],
            birth_late=birth_late[0], birth_late_sd=birth_late[1], eol_late=eol_late[0],
            ga_only_birth_late=None if ga_only_late is None else ga_only_late[0],
            control_birth_late=None if control_late is None else control_late[0],
            drift_bound=drift_bound, gen_onset=gen_onset, gen_half_max=gen_half_max,
            innate_share=innate_share, n_seeds=birth.shape[0],
        ))

    def sort_key(row):
        absorbed = row['classification'] in (BALDWIN, PURELY_EVOLVED)
        group = 0 if absorbed else (1 if row['classification'] == LEARNED_ONLY else 2)
        onset = row['gen_onset'] if row['gen_onset'] is not None else 10**6
        half = row['gen_half_max'] if row['gen_half_max'] is not None else 10**6
        return (group, onset, half)

    return sorted(rows, key=sort_key)


def _show(value, digits=3):
    return '-' if value is None else (f'{value:.{digits}f}' if isinstance(value, float) else str(value))


def format_absorption_table(rows):
    """A plain-text table of the absorption results"""
    header = ['Trait', 'Class', 'Learned early', 'Birth late', 'Drift bound', 'Onset gen', 'Half-max gen', 'Innate share']
    body = [[r['label'], r['classification'], _show(r['learned_early']), _show(r['birth_late']),
             _show(r['drift_bound']), _show(r['gen_onset']), _show(r['gen_half_max']),
             _show(r['innate_share'], 2)] for r in rows]
    widths = [max(len(line[i]) for line in [header] + body) for i in range(len(header))]
    lines = ['  '.join(cell.ljust(width) for cell, width in zip(line, widths)) for line in [header] + body]
    lines.insert(1, '  '.join('-' * width for width in widths))
    return '\n'.join(lines)


def save_absorption_csv(rows, out_path):
    """Write the absorption results to a csv file"""
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('' if v is None else v) for k, v in row.items()})


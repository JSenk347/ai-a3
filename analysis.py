"""Reads the saved results files, measures traits, and makes the figures

Only reads files written by experiment.py, it never runs the agent or the GA.
Every trait is signed so that a higher value means the helpful direction.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from shared import ACTIONS, FEATURES, GENOME_SHAPE, LIFESPAN, weight


CONDITIONS = ['baldwin', 'ga_only', 'no_selection']

CONDITION_LABELS = {
    'baldwin': 'GA + learning',
    'ga_only': 'GA only',
    'no_selection': 'Learning only (no selection)',
}

CONDITION_COLORS = {
    'baldwin': '#0072B2',
    'ga_only': '#E69F00',
    'no_selection': '#009E73',
}
BIRTH_COLOR = '#0072B2'
END_OF_LIFE_COLOR = '#D55E00'

# FROZEN before the 50 agents x 200 generations runs: do not tune these to the new results.
# They (and the sem-based drift bound in analyze_trait_absorption) were set on the 25 x 100 pilot in results_100gen/.
EARLY_WINDOW = 3
LATE_WINDOW = 10
MIN_LEARN_EFFECT = 0.015
MIN_WEIGHT_EFFECT = 0.08
REACHABLE_GOAL_DIRECTIONS = ('right', 'down')


def _mean_over(weights, pairs):
    """Average the weight(action, feature) of every (action, feature) pair"""
    values = []
    for action, feature in pairs:
        values.append(weight(weights, action, feature))
    return np.mean(values, axis=0)


def hazard_avoidance(w):
    """Negative weight on moving toward a hazard, sign flipped so higher = avoids more"""
    pairs = [(d, f'hazard_{d}') for d in ACTIONS]
    return -_mean_over(w, pairs)


def goal_attraction(w):
    """Positive weight on moving toward a sensed goal
    The goal is fixed at the bottom-right cell, so goal_up and goal_left are never 1"""
    pairs = [(d, f'goal_{d}') for d in REACHABLE_GOAL_DIRECTIONS]
    return _mean_over(w, pairs)


def wall_avoidance(w):
    """Negative weight on moving into a wall, sign flipped so higher = avoids more"""
    pairs = [(d, f'wall_{d}') for d in ACTIONS]
    return -_mean_over(w, pairs)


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
    weights_array = np.asarray(weights, dtype=float)
    return TRAITS[trait_name](weights_array)


def compute_all_traits(weights):
    """Every trait, as a dict of name -> array of shape (...)"""
    results = {}
    for name in TRAITS:
        results[name] = compute_trait(weights, name)
    return results


def _align_axis(array, saved_names, wanted_names, axis, what):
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
    """Read one results file saved by experiment.py and check its shapes"""
    with np.load(path, allow_pickle=False) as data:
        birth = np.array(data['birth_weights'], dtype=float)
        final = np.array(data['end_weights'], dtype=float)
        fitness = np.array(data['fitness'], dtype=float)
        newborn = np.array(data['newborn'], dtype=float)

        config = {}
        if 'config' in data.files:
            config = json.loads(data['config'].item())

        condition = str(config.get('condition', ''))
        seed = int(config.get('seed', -1))

        saved_actions = None
        if 'actions' in data.files:
            saved_actions = data['actions']

        saved_features = None
        if 'features' in data.files:
            saved_features = data['features']

    generations, agents = fitness.shape
    expected = (generations, agents) + GENOME_SHAPE
    for name, array in [('birth_weights', birth), ('end_weights', final)]:
        if array.shape != expected:
            raise ValueError(f'{path}: {name} has shape {array.shape}, expected {expected}')
    if newborn.shape != fitness.shape:
        raise ValueError(f'{path}: newborn shape {newborn.shape} != fitness shape {fitness.shape}')

    if saved_actions is not None:
        birth = _align_axis(birth, saved_actions, ACTIONS, axis=-2, what='actions')
        final = _align_axis(final, saved_actions, ACTIONS, axis=-2, what='actions')
    if saved_features is not None:
        birth = _align_axis(birth, saved_features, FEATURES, axis=-1, what='features')
        final = _align_axis(final, saved_features, FEATURES, axis=-1, what='features')

    return {
        'birth': birth,
        'final': final,
        'fitness': fitness,
        'newborn': newborn,
        'condition': condition,
        'seed': seed,
        'config': config,
    }


def _stack(files):
    """Stack (seed, file contents) pairs along a new leading seed axis
    birth and final become (seeds, generations, agents, 4, 13), fitness and newborn (seeds, generations, agents)"""
    files = sorted(files, key=lambda item: item[0])

    shapes = {item[1]['fitness'].shape for item in files}
    if len(shapes) != 1:
        raise ValueError(f'seeds disagree on (generations, agents): {sorted(shapes)}')

    return {
        'birth': np.stack([d['birth'] for _, d in files]),
        'final': np.stack([d['final'] for _, d in files]),
        'fitness': np.stack([d['fitness'] for _, d in files]),
        'newborn': np.stack([d['newborn'] for _, d in files]),
        'seeds': [seed for seed, _ in files],
        'configs': [d['config'] for _, d in files],
    }


def load_condition_runs(results_dir):
    """Load results/<condition>_seed<N>.npz for every condition that has files"""
    pattern = re.compile(r'^(' + '|'.join(CONDITIONS) + r')_seed(\d+)\.npz$')
    found = {}

    for path in sorted(Path(results_dir).glob('*.npz')):
        match = pattern.match(path.name)
        if not match:
            continue
        condition = match.group(1)
        seed = int(match.group(2))
        if condition not in found:
            found[condition] = []
        found[condition].append((seed, load_seed_file(path)))

    runs = {}
    for condition in CONDITIONS:
        if condition in found:
            runs[condition] = _stack(found[condition])
    return runs


def load_lifespan_sweep(results_dir, condition='baldwin', default_dir=None):
    """Load lifespan sweep files plus the default-lifespan run (from default_dir if given,
    else results_dir), returns {lifespan: stacked run}"""
    sweep_pattern = re.compile(r'^' + condition + r'_life(\d+)_seed(\d+)\.npz$')
    default_pattern = re.compile(r'^' + condition + r'_seed(\d+)\.npz$')
    found = {}

    for path in sorted(Path(results_dir).glob('*.npz')):
        match = sweep_pattern.match(path.name)
        if not match:
            continue
        life = int(match.group(1))
        seed = int(match.group(2))
        if life not in found:
            found[life] = []
        found[life].append((seed, load_seed_file(path)))

    if not found:
        return {}

    for path in sorted(Path(default_dir or results_dir).glob('*.npz')):
        match = default_pattern.match(path.name)
        if not match:
            continue
        seed = int(match.group(1))
        loaded = load_seed_file(path)
        life = int(loaded['config'].get('lifespan', LIFESPAN))
        if life not in found:
            found[life] = []
        existing_seeds = [s for s, _ in found[life]]
        if seed not in existing_seeds:
            found[life].append((seed, loaded))

    sweep = {}
    for life in sorted(found):
        sweep[life] = _stack(found[life])
    return sweep


def summarize_seeds(per_seed_curves, band='sd'):
    """Mean and spread across seeds. Input has shape (seeds, generations)"""
    curves = np.asarray(per_seed_curves, dtype=float)
    n_seeds = curves.shape[0]

    if n_seeds > 1:
        sd = curves.std(axis=0, ddof=1)
    else:
        sd = np.zeros(curves.shape[1:])

    sem = sd / np.sqrt(n_seeds)
    if band == 'sem':
        spread = sem
    else:
        spread = sd

    return {
        'mean': curves.mean(axis=0),
        'sd': sd,
        'sem': sem,
        'band': spread,
        'n_seeds': n_seeds,
    }


def _population_mean(array):
    """Average over the agents in each generation: (S, G, A) -> (S, G)"""
    return array.mean(axis=2)


def trait_curves(run, trait_name):
    """Per-seed, per-generation trait curves for birth and end of life, each (S, G)"""
    birth = _population_mean(compute_trait(run['birth'], trait_name))
    end_of_life = _population_mean(compute_trait(run['final'], trait_name))
    return birth, end_of_life


def _mean_sd(values):
    """Mean and sd (across seeds) of a 1-D array of per-seed numbers"""
    values = np.asarray(values, dtype=float)
    if len(values) > 1:
        sd = float(values.std(ddof=1))
    else:
        sd = 0.0
    return float(values.mean()), sd


BALDWIN = 'Baldwin (learned then absorbed)'
PURELY_EVOLVED = 'Purely evolved'
LEARNED_ONLY = 'Learned only (not absorbed)'
NO_EFFECT = 'No clear effect'


def _first_sustained(curve, bound, hold=3):
    """First generation where the curve is at/above bound and stays there for `hold` generations"""
    for g in range(len(curve)):
        window_end = g + min(hold, len(curve) - g)
        window = curve[g:window_end]
        if np.all(window >= bound):
            return g
    return None


def analyze_trait_absorption(runs, min_effect=MIN_WEIGHT_EFFECT, min_learn=MIN_LEARN_EFFECT):
    """For each trait: is it learned early, is it in the genome late, and when did it get there"""
    if 'baldwin' not in runs:
        raise ValueError('need baldwin results to look for the Baldwin effect')

    main = runs['baldwin']
    n_gen = main['fitness'].shape[1]
    early = slice(0, min(EARLY_WINDOW, n_gen))
    late = slice(n_gen - min(LATE_WINDOW, n_gen), n_gen)

    rows = []
    for name in TRAITS:
        birth, eol = trait_curves(main, name)
        learned = eol - birth

        learned_early_mean, learned_early_sd = _mean_sd(learned[:, early].mean(axis=1))
        birth_early_mean, _ = _mean_sd(birth[:, early].mean(axis=1))
        eol_early_mean, _ = _mean_sd(eol[:, early].mean(axis=1))
        birth_late_mean, birth_late_sd = _mean_sd(birth[:, late].mean(axis=1))
        eol_late_mean, _ = _mean_sd(eol[:, late].mean(axis=1))

        ga_only_birth_late = None
        if 'ga_only' in runs:
            only_birth, _ = trait_curves(runs['ga_only'], name)
            ga_only_birth_late, _ = _mean_sd(only_birth[:, late].mean(axis=1))

        drift_bound = min_effect
        control_birth_late = None
        if 'no_selection' in runs:
            control_birth, _ = trait_curves(runs['no_selection'], name)
            control_stats = summarize_seeds(control_birth)
            drift_estimate = control_stats['mean'].max() + 2 * control_stats['sem'].max()
            drift_bound = max(min_effect, drift_estimate)
            control_birth_late, _ = _mean_sd(control_birth[:, late].mean(axis=1))

        is_learned = learned_early_mean >= min_learn
        is_absorbed = birth_late_mean >= drift_bound

        if is_learned and is_absorbed:
            classification = BALDWIN
        elif is_absorbed:
            classification = PURELY_EVOLVED
        elif is_learned:
            classification = LEARNED_ONLY
        else:
            classification = NO_EFFECT

        gen_onset = None
        gen_half_max = None
        if is_absorbed:
            birth_mean = birth.mean(axis=0)
            gen_onset = _first_sustained(birth_mean, drift_bound)
            above_half = np.flatnonzero(birth_mean >= 0.5 * birth_late_mean)
            if len(above_half) > 0:
                gen_half_max = int(above_half[0])

        innate_share = None
        if eol_late_mean > 1e-6:
            innate_share = birth_late_mean / eol_late_mean

        rows.append({
            'trait': name,
            'label': TRAIT_LABELS[name],
            'classification': classification,
            'learned_early': learned_early_mean,
            'learned_early_sd': learned_early_sd,
            'birth_early': birth_early_mean,
            'eol_early': eol_early_mean,
            'birth_late': birth_late_mean,
            'birth_late_sd': birth_late_sd,
            'eol_late': eol_late_mean,
            'ga_only_birth_late': ga_only_birth_late,
            'control_birth_late': control_birth_late,
            'drift_bound': drift_bound,
            'gen_onset': gen_onset,
            'gen_half_max': gen_half_max,
            'innate_share': innate_share,
            'n_seeds': birth.shape[0],
        })

    def sort_key(row):
        if row['classification'] in (BALDWIN, PURELY_EVOLVED):
            group = 0
        elif row['classification'] == LEARNED_ONLY:
            group = 1
        else:
            group = 2

        onset = row['gen_onset']
        if onset is None:
            onset = 10**6

        half = row['gen_half_max']
        if half is None:
            half = 10**6

        return (group, onset, half)

    return sorted(rows, key=sort_key)


def _format_cell(value, digits=3):
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def format_absorption_table(rows):
    """A plain-text table of the absorption results"""
    header = [
        'Trait',
        'Class',
        'Learned early',
        'Birth late',
        'Drift bound',
        'Onset gen',
        'Half-max gen',
        'Innate share',
    ]

    body = []
    for r in rows:
        body.append([
            r['label'],
            r['classification'],
            _format_cell(r['learned_early']),
            _format_cell(r['birth_late']),
            _format_cell(r['drift_bound']),
            _format_cell(r['gen_onset']),
            _format_cell(r['gen_half_max']),
            _format_cell(r['innate_share'], 2),
        ])

    all_rows = [header] + body
    widths = []
    for col in range(len(header)):
        widest = max(len(line[col]) for line in all_rows)
        widths.append(widest)

    lines = []
    for line in all_rows:
        padded = [cell.ljust(width) for cell, width in zip(line, widths)]
        lines.append('  '.join(padded))

    divider = '  '.join('-' * width for width in widths)
    lines.insert(1, divider)
    return '\n'.join(lines)


def save_absorption_csv(rows, out_path):
    """Write the absorption results to a csv file"""
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            clean_row = {}
            for key, value in row.items():
                if value is None:
                    clean_row[key] = ''
                else:
                    clean_row[key] = value
            writer.writerow(clean_row)


def _style(ax, xlabel='Generation', ylabel=None, title=None):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)


def _line(ax, stats, color, label, linestyle='-', x=None):
    """A mean line with a shaded band across seeds"""
    if x is None:
        x = np.arange(len(stats['mean']))
    ax.plot(x, stats['mean'], color=color, linestyle=linestyle, linewidth=2, label=label)
    lower = stats['mean'] - stats['band']
    upper = stats['mean'] + stats['band']
    ax.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)


def _band_name(band):
    if band == 'sem':
        return 'SEM'
    return 'SD'


def _n_seeds(runs):
    return min(run['fitness'].shape[0] for run in runs.values())


def plot_fitness(runs, out_path, band='sd'):
    """Figure 1: fitness per generation for each condition"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for condition in CONDITIONS:
        if condition in runs:
            per_seed = _population_mean(runs[condition]['fitness'])
            stats = summarize_seeds(per_seed, band)
            _line(ax, stats, CONDITION_COLORS[condition], CONDITION_LABELS[condition])

    title = f'Fitness per generation (mean ± {_band_name(band)} across {_n_seeds(runs)} seeds)'
    _style(ax, ylabel='Fitness (total reward over one life)', title=title)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_baldwin_trait(runs, trait_name, out_path, band='sd'):
    """Figure 2 (main): one trait at birth and at end of life, and against the controls"""
    label = TRAIT_LABELS[trait_name]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    birth, eol = trait_curves(runs['baldwin'], trait_name)
    _line(left, summarize_seeds(birth, band), BIRTH_COLOR, 'At birth (genome)')
    _line(left, summarize_seeds(eol, band), END_OF_LIFE_COLOR, 'End of life (after learning)', linestyle='--')
    _style(left, ylabel=f'{label} (weight units)', title='GA + learning: genome vs learned')
    left.legend(loc='best', fontsize=8)

    for condition in CONDITIONS:
        if condition in runs:
            birth_c, _ = trait_curves(runs[condition], trait_name)
            stats = summarize_seeds(birth_c, band)
            _line(right, stats, CONDITION_COLORS[condition], CONDITION_LABELS[condition])

    _style(right, title='At birth, by condition')
    right.legend(loc='best', fontsize=8)

    fig.suptitle(f'{label}: mean ± {_band_name(band)} across {_n_seeds(runs)} seeds', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_newborn_score(runs, out_path, band='sd'):
    """Figure 3: how well the birth genome does with learning switched off"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for condition in CONDITIONS:
        if condition in runs:
            per_seed = _population_mean(runs[condition]['newborn'])
            stats = summarize_seeds(per_seed, band)
            _line(ax, stats, CONDITION_COLORS[condition], CONDITION_LABELS[condition])

    title = f'Newborn score per generation (mean ± {_band_name(band)} across {_n_seeds(runs)} seeds)'
    _style(ax, ylabel='Newborn score (reward with learning off)', title=title)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _late_per_seed(array):
    """Average of the last generations for each seed: (S, G, A) or (S, G) -> (S,)"""
    if array.ndim == 3:
        per_seed = array.mean(axis=2)
    else:
        per_seed = array
    n_gen = per_seed.shape[1]
    start = n_gen - min(LATE_WINDOW, n_gen)
    return per_seed[:, start:].mean(axis=1)


def plot_lifespan_sweep(sweep_runs, trait_name, out_path, band='sd'):
    """Figure 3b: how the result changes with lifespan"""
    lifespans = list(sweep_runs)
    label = TRAIT_LABELS[trait_name]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    def errorbars(ax, values_by_life, color, name, linestyle='-'):
        means = []
        spreads = []
        for values in values_by_life:
            means.append(values.mean())
            if len(values) > 1:
                sd = values.std(ddof=1)
            else:
                sd = 0.0
            if band == 'sem':
                spreads.append(sd / np.sqrt(len(values)))
            else:
                spreads.append(sd)

        ax.errorbar(
            lifespans,
            means,
            yerr=spreads,
            color=color,
            linestyle=linestyle,
            marker='o',
            capsize=3,
            linewidth=2,
            label=name,
        )

    fitness_by_life = [_late_per_seed(sweep_runs[L]['fitness']) for L in lifespans]
    newborn_by_life = [_late_per_seed(sweep_runs[L]['newborn']) for L in lifespans]
    errorbars(left, fitness_by_life, BIRTH_COLOR, 'Fitness (with learning)')
    errorbars(left, newborn_by_life, END_OF_LIFE_COLOR, 'Newborn score (learning off)', linestyle='--')
    _style(left, xlabel='Lifespan (steps)', ylabel='Reward', title='Performance in the last generations')
    left.legend(loc='best', fontsize=8)

    birth_values = []
    eol_values = []
    for L in lifespans:
        birth, eol = trait_curves(sweep_runs[L], trait_name)
        birth_values.append(_late_per_seed(birth))
        eol_values.append(_late_per_seed(eol))
    errorbars(right, birth_values, BIRTH_COLOR, 'At birth (genome)')
    errorbars(right, eol_values, END_OF_LIFE_COLOR, 'End of life', linestyle='--')
    _style(right, xlabel='Lifespan (steps)', ylabel=f'{label} (weight units)', title=f'{label} in the last generations')
    right.legend(loc='best', fontsize=8)

    n_seeds = min(r['fitness'].shape[0] for r in sweep_runs.values())
    suptitle = (
        f'Lifespan sweep, GA + learning '
        f'(mean ± {_band_name(band)} across {n_seeds} seeds, last {LATE_WINDOW} generations)'
    )
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_all_traits(runs, summary_rows, out_path, band='sd'):
    """Figure 4: every trait on its own panel, plus a timeline of when absorbed traits arrive"""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    panels = axes.ravel()

    for ax, row in zip(panels, summary_rows):
        name = row['trait']
        birth, eol = trait_curves(runs['baldwin'], name)
        _line(ax, summarize_seeds(birth, band), BIRTH_COLOR, 'GA + learning: birth')
        _line(ax, summarize_seeds(eol, band), END_OF_LIFE_COLOR, 'GA + learning: end of life', linestyle='--')

        if 'ga_only' in runs:
            only_birth, _ = trait_curves(runs['ga_only'], name)
            _line(ax, summarize_seeds(only_birth, band), CONDITION_COLORS['ga_only'], 'GA only: birth')

        if 'no_selection' in runs:
            control_birth, _ = trait_curves(runs['no_selection'], name)
            _line(ax, summarize_seeds(control_birth, band), CONDITION_COLORS['no_selection'], 'Learning only: birth')

        ax.axhline(0, color='black', linewidth=0.6)
        onset_text = ''
        if row['gen_onset'] is not None:
            ax.axvline(row['gen_onset'], color='gray', linestyle=':', linewidth=1.2)
            onset_text = f' (onset gen {row["gen_onset"]})'

        title = f'{row["label"]}\n{row["classification"]}{onset_text}'
        _style(ax, ylabel='Weight units', title=title)

    timeline = None
    if len(summary_rows) < len(panels):
        timeline = panels[len(summary_rows)]

    if timeline is not None:
        absorbed = [r for r in summary_rows if r['gen_onset'] is not None]
        n_gen = runs['baldwin']['fitness'].shape[1]

        if absorbed:
            labelled = set()
            for y, row in enumerate(absorbed):
                timeline.plot([0, n_gen - 1], [y, y], color='lightgray', linewidth=1, zorder=1)

                onset_label = None
                if 'onset' not in labelled:
                    onset_label = 'Onset'
                    labelled.add('onset')
                timeline.scatter(row['gen_onset'], y, s=70, color=BIRTH_COLOR, zorder=3, label=onset_label)

                if row['gen_half_max'] is not None:
                    half_label = None
                    if 'half' not in labelled:
                        half_label = 'Half of final level'
                        labelled.add('half')
                    timeline.scatter(
                        row['gen_half_max'],
                        y,
                        s=70,
                        marker='D',
                        color=END_OF_LIFE_COLOR,
                        zorder=3,
                        label=half_label,
                    )

            timeline.set_yticks(range(len(absorbed)))
            timeline.set_yticklabels([r['label'] for r in absorbed])
            timeline.invert_yaxis()
            timeline.set_xlim(-1, n_gen)
            timeline.legend(loc='upper right', fontsize=8)
        else:
            timeline.text(0.5, 0.5, 'No trait was absorbed', ha='center', va='center', transform=timeline.transAxes)
        _style(timeline, title='Order of absorption into the genome')

    for ax in panels[len(summary_rows) + 1:]:
        ax.axis('off')

    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9)
    fig.suptitle(f'All traits, mean ± {_band_name(band)} across {_n_seeds(runs)} seeds', fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_all_outputs(results_dir, out_dir, main_trait='hazard_avoidance', band='sd', verbose=True):
    """Load results, print the table, and write the csv and every figure that has data"""
    runs = load_condition_runs(results_dir)
    if 'baldwin' not in runs:
        raise SystemExit(f'No baldwin_seed<N>.npz files found in {results_dir}')

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        for condition, run in runs.items():
            n_seeds, n_gen, n_agents = run['fitness'].shape[:3]
            print(f'{condition}: {n_seeds} seeds, {n_gen} generations, {n_agents} agents')
        config = runs['baldwin']['configs'][0]
        if config:
            print('config:', json.dumps(config))
        print()

    rows = analyze_trait_absorption(runs)
    if verbose:
        print(format_absorption_table(rows))
    save_absorption_csv(rows, out_dir / 'trait_summary.csv')

    plot_fitness(runs, out_dir / 'fig1_fitness.png', band)
    plot_baldwin_trait(runs, main_trait, out_dir / 'fig2_baldwin_trait.png', band)
    plot_newborn_score(runs, out_dir / 'fig3_newborn_score.png', band)
    plot_all_traits(runs, rows, out_dir / 'fig4_trait_absorption_order.png', band)

    sweep = load_lifespan_sweep(results_dir)
    if sweep:
        plot_lifespan_sweep(sweep, main_trait, out_dir / 'fig3b_lifespan_sweep.png', band)
    elif verbose:
        print('\n(no lifespan sweep files found, skipping fig3b)')
    return runs, rows


def main():
    parser = argparse.ArgumentParser(description='Trait measures and figures for A3')
    parser.add_argument('--results', default='results/main_50x200', help='folder with the .npz files')
    parser.add_argument('--out', default='figures/main_50x200', help='folder for figures and the csv')
    parser.add_argument('--main-trait', default='hazard_avoidance', choices=list(TRAITS))
    parser.add_argument('--band', default='sd', choices=['sd', 'sem'], help='what the shaded bands show')
    args = parser.parse_args()
    make_all_outputs(args.results, args.out, args.main_trait, args.band)


if __name__ == '__main__':
    main()

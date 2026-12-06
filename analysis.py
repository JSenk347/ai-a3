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


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax, xlabel='Generation', ylabel=None, title=None):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)


def _line(ax, stats, color, label, linestyle='-', x=None):
    """A mean line with a shaded band across seeds"""
    x = np.arange(len(stats['mean'])) if x is None else x
    ax.plot(x, stats['mean'], color=color, linestyle=linestyle, linewidth=2, label=label)
    ax.fill_between(x, stats['mean'] - stats['band'], stats['mean'] + stats['band'],
                    color=color, alpha=0.18, linewidth=0)


def _band_name(band):
    return 'SEM' if band == 'sem' else 'SD'


def _n_seeds(runs):
    return min(run['fitness'].shape[0] for run in runs.values())


def plot_fitness(runs, out_path, band='sd'):
    """Figure 1: fitness per generation for each condition"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for condition in CONDITIONS:
        if condition in runs:
            stats = summarize_seeds(_per_seed(runs[condition]['fitness']), band)
            _line(ax, stats, CONDITION_COLORS[condition], CONDITION_LABELS[condition])
    _style(ax, ylabel='Fitness (total reward over one life)',
           title=f'Fitness per generation (mean ± {_band_name(band)} across {_n_seeds(runs)} seeds)')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_baldwin_trait(runs, trait_name, out_path, band='sd'):
    """Figure 2 (main): one trait at birth and at end of life, and against the controls"""
    label = TRAIT_LABELS[trait_name]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    birth, eol = trait_curves(runs['ga_learning'], trait_name)
    _line(left, summarize_seeds(birth, band), BIRTH_COLOR, 'At birth (genome)')
    _line(left, summarize_seeds(eol, band), END_OF_LIFE_COLOR, 'End of life (after learning)', linestyle='--')
    _style(left, ylabel=f'{label} (weight units)', title='GA + learning: genome vs learned')
    left.legend(loc='best', fontsize=8)

    for condition in CONDITIONS:
        if condition in runs:
            birth_c, _ = trait_curves(runs[condition], trait_name)
            _line(right, summarize_seeds(birth_c, band), CONDITION_COLORS[condition], CONDITION_LABELS[condition])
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
            stats = summarize_seeds(_per_seed(runs[condition]['newborn']), band)
            _line(ax, stats, CONDITION_COLORS[condition], CONDITION_LABELS[condition])
    _style(ax, ylabel='Newborn score (reward with learning off)',
           title=f'Newborn score per generation (mean ± {_band_name(band)} across {_n_seeds(runs)} seeds)')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _late_per_seed(array):
    """Average of the last generations for each seed: (S, G, A) or (S, G) -> (S,)"""
    per_seed = array.mean(axis=2) if array.ndim == 3 else array
    n_gen = per_seed.shape[1]
    return per_seed[:, n_gen - min(LATE_GENERATIONS, n_gen):].mean(axis=1)


def plot_lifespan_sweep(sweep_runs, trait_name, out_path, band='sd'):
    """Figure 3b: how the result changes with lifespan"""
    lifespans = list(sweep_runs)
    label = TRAIT_LABELS[trait_name]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    def errorbars(ax, values_by_life, color, name, linestyle='-'):
        means = [v.mean() for v in values_by_life]
        spreads = [(v.std(ddof=1) if len(v) > 1 else 0.0) / (np.sqrt(len(v)) if band == 'sem' else 1) for v in values_by_life]
        ax.errorbar(lifespans, means, yerr=spreads, color=color, linestyle=linestyle,
                    marker='o', capsize=3, linewidth=2, label=name)

    errorbars(left, [_late_per_seed(sweep_runs[L]['fitness']) for L in lifespans], BIRTH_COLOR, 'Fitness (with learning)')
    errorbars(left, [_late_per_seed(sweep_runs[L]['newborn']) for L in lifespans], END_OF_LIFE_COLOR,
              'Newborn score (learning off)', linestyle='--')
    _style(left, xlabel='Lifespan (steps)', ylabel='Reward', title='Performance in the last generations')
    left.legend(loc='best', fontsize=8)

    birth_values, eol_values = [], []
    for L in lifespans:
        birth, eol = trait_curves(sweep_runs[L], trait_name)
        birth_values.append(_late_per_seed(birth))
        eol_values.append(_late_per_seed(eol))
    errorbars(right, birth_values, BIRTH_COLOR, 'At birth (genome)')
    errorbars(right, eol_values, END_OF_LIFE_COLOR, 'End of life', linestyle='--')
    _style(right, xlabel='Lifespan (steps)', ylabel=f'{label} (weight units)', title=f'{label} in the last generations')
    right.legend(loc='best', fontsize=8)

    n_seeds = min(r['fitness'].shape[0] for r in sweep_runs.values())
    fig.suptitle(f'Lifespan sweep, GA + learning (mean ± {_band_name(band)} across {n_seeds} seeds, '
                 f'last {LATE_GENERATIONS} generations)', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_all_traits(runs, summary_rows, out_path, band='sd'):
    """Figure 4: every trait on its own panel, plus a timeline of when absorbed traits arrive"""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    panels = axes.ravel()

    for ax, row in zip(panels, summary_rows):
        name = row['trait']
        birth, eol = trait_curves(runs['ga_learning'], name)
        _line(ax, summarize_seeds(birth, band), BIRTH_COLOR, 'GA + learning: birth')
        _line(ax, summarize_seeds(eol, band), END_OF_LIFE_COLOR, 'GA + learning: end of life', linestyle='--')
        if 'ga_only' in runs:
            only_birth, _ = trait_curves(runs['ga_only'], name)
            _line(ax, summarize_seeds(only_birth, band), CONDITION_COLORS['ga_only'], 'GA only: birth')
        if 'learning_only' in runs:
            control_birth, _ = trait_curves(runs['learning_only'], name)
            _line(ax, summarize_seeds(control_birth, band), CONDITION_COLORS['learning_only'], 'Learning only: birth')
        ax.axhline(0, color='black', linewidth=0.6)
        if row['gen_onset'] is not None:
            ax.axvline(row['gen_onset'], color='gray', linestyle=':', linewidth=1.2)
        onset = '' if row['gen_onset'] is None else f' (onset gen {row["gen_onset"]})'
        _style(ax, ylabel='Weight units', title=f'{row["label"]}\n{row["classification"]}{onset}')

    # last panel: when did each absorbed trait reach the genome
    timeline = panels[len(summary_rows)] if len(summary_rows) < len(panels) else None
    if timeline is not None:
        absorbed = [r for r in summary_rows if r['gen_onset'] is not None]
        n_gen = runs['ga_learning']['fitness'].shape[1]
        if absorbed:
            for y, row in enumerate(absorbed):
                timeline.plot([0, n_gen - 1], [y, y], color='lightgray', linewidth=1, zorder=1)
                timeline.scatter(row['gen_onset'], y, s=70, color=BIRTH_COLOR, zorder=3,
                                 label='Onset' if y == 0 else None)
                if row['gen_half_max'] is not None:
                    timeline.scatter(row['gen_half_max'], y, s=70, marker='D', color=END_OF_LIFE_COLOR, zorder=3,
                                     label='Half of final level' if y == 0 else None)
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


# ---------------------------------------------------------------------------
# Running everything
# ---------------------------------------------------------------------------

def make_all_outputs(results_dir, out_dir, main_trait='hazard_avoidance', band='sd', verbose=True):
    """Load results, print the table, and write the csv and every figure that has data"""
    runs = load_condition_runs(results_dir)
    if 'ga_learning' not in runs:
        raise SystemExit(f'No ga_learning_seed<N>.npz files found in {results_dir}')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        for condition, run in runs.items():
            n_seeds, n_gen, n_agents = run['fitness'].shape[:3]
            print(f'{condition}: {n_seeds} seeds, {n_gen} generations, {n_agents} agents')
        config = runs['ga_learning']['configs'][0]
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
    parser.add_argument('--results', default='results', help='folder with the .npz files')
    parser.add_argument('--out', default='figures', help='folder for figures and the csv')
    parser.add_argument('--main-trait', default='hazard_avoidance', choices=list(TRAITS))
    parser.add_argument('--band', default='sd', choices=['sd', 'sem'], help='what the shaded bands show')
    args = parser.parse_args()
    make_all_outputs(args.results, args.out, args.main_trait, args.band)


if __name__ == '__main__':
    main()

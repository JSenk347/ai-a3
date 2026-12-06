"""Standalone tests for ga.py using a simple toy fitness problem"""

import numpy as np

import ga
from shared import GENOME_SHAPE


def toy_fitness(genome, target):
    """Score a genome by how close it is to the target (0.0 is perfect)"""
    # negative average error so that higher scores are better
    return -float(np.mean(np.abs(genome - target)))

def run_toy_ga(generations=100, pop_size=30, use_selection=True, seed=0):
    """Run the GA on the toy problem and return the starting and ending best scores"""
    # generating random numbers with a fixed seed ensures reproducibility
    rng = np.random.default_rng(seed)
    target = np.ones(GENOME_SHAPE, dtype=float)
    population = ga.random_population(pop_size, rng=rng)

    start_scores = [toy_fitness(g, target) for g in population]
    start_best = max(start_scores)

    for _ in range(generations):
        scores = [toy_fitness(g, target) for g in population]
        population = ga.next_generation(
            population,
            scores,
            use_selection=use_selection,
            rng=rng,
        )

    end_scores = [toy_fitness(g, target) for g in population]
    end_best = max(end_scores)
    return start_best, end_best


if __name__ == '__main__':
    # testing with selection ON, the GA should climb much closer to 0.0
    start_on, end_on = run_toy_ga(use_selection=True, seed=42)
    print(f'Selection ON  -> start: {start_on:.3f}, end: {end_on:.3f}')
    # 0.3 is arbitrary, but it should be a big enough gap to show that selection is important
    assert end_on > start_on + 0.3, 'GA should improve when selection is on'

    # testing with selection OFF, it should NOT evolve like selection ON
    start_off, end_off = run_toy_ga(use_selection=False, seed=42)
    print(f'Selection OFF -> start: {start_off:.3f}, end: {end_off:.3f}')
    # 0.3 is arbitrary, but it should be a big enough gap to show that selection is important
    assert end_off < end_on - 0.3, 'No-selection control should not evolve'

    # testing with same seed should give the exact same numbers
    run1 = run_toy_ga(use_selection=True, seed=99)
    run2 = run_toy_ga(use_selection=True, seed=99)
    print(f'Reproducible  -> run1: {run1[1]:.3f}, run2: {run2[1]:.3f}')
    assert run1 == run2, 'Same seed should produce identical results'

    print('All GA tests passed!')
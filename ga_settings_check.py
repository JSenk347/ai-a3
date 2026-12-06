"""Checking how mutation_size and tournament_size affect GA performance"""

import numpy as np

import ga
from shared import GENOME_SHAPE


def toy_fitness(genome, target):
    """Scoring a genome by how close it is to the target (0.0 is perfect)"""
    # negative average error so that higher scores are better
    return -float(np.mean(np.abs(genome - target)))


def run_setting(mutation_size, tournament_size, generations=100, pop_size=30, seeds=5):
    """Running one GA setting across multiple seeds and return the average final best score"""
    target = np.ones(GENOME_SHAPE, dtype=float)
    final_scores = []

    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        population = ga.random_population(pop_size, rng=rng)

        for _ in range(generations):
            scores = [toy_fitness(g, target) for g in population]
            population = ga.next_generation(
                population,
                scores,
                tournament_size=tournament_size,
                mutation_size=mutation_size,
                rng=rng,
            )

        end_scores = [toy_fitness(g, target) for g in population]
        final_scores.append(max(end_scores))
    # returning mean of the best scores from each seed, so we can compare settings
    return float(np.mean(final_scores))


if __name__ == '__main__':
    mutation_sizes = [0.02, 0.1, 0.5]
    tournament_sizes = [2, 3, 7]

    print('Average final best score over 5 seeds (the closer the val is to 0.0 is better):')
    print()

    for m_size in mutation_sizes:
        for t_size in tournament_sizes:
            avg_score = run_setting(m_size, t_size)
            print(f'mutation_size= {m_size:<4} | tournament_size= {t_size} -> {avg_score:.3f}')
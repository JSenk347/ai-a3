"""Genetic algorithm that evolves the agents' starting weights"""

import numpy as np

from shared import GENOME_SHAPE


def random_population(n, spread=0.1, rng=None):
    """Making n amount of random starting genomes"""
    if rng is None:
        rng = np.random.default_rng()
    return [rng.normal(0.0, spread, size=GENOME_SHAPE) for _ in range(n)]

def get_elites(population, fitness, count):
    """Return copies of the top genomes with the highest fitness score"""
    if count <= 0:
        return []
    # argsort returns the positions (index) form lowest to highest, we then reverse it, and select the first count values (being the highest)
    best_indices = np.argsort(fitness)[::-1][:count]
    return [population[i].copy() for i in best_indices]

def select_parent(population, fitness, tournament_size=3, use_selection=True, rng=None):
    """Picking one parent from the population using tournament selection or completely at random if selection is off"""
    if rng is None:
        rng = np.random.default_rng()

    # no-selection mode: ignore fitness and pick any genome at random
    if not use_selection:
        pick = rng.integers(len(population))
        return population[pick]

    # grab a small random group and pick the one with the highest score
    group_size = min(tournament_size, len(population))
    # replace=False ensures we don't pick the same genome twice
    candidates = rng.choice(len(population), size=group_size, replace=False)

    best = candidates[0]
    for i in candidates[1:]:
        if fitness[i] > fitness[best]:
            best = i
    return population[best]

def next_generation(
    population, # list of genomes in the current population
    fitness, # list of fitness scores for each genome in the population
    tournament_size=3, # number of genomes to compete in each tournament
    mutation_rate=0.2, # probability of each weight being mutated
    mutation_size=0.1, # how much to change each weight by if it is mutated
    elitism=2, # number of best genomes to carry over unchanged
    use_selection=True, # wether to use score-based selection or just random selection
    rng=None,
):
    """Breeding the next gen of genomes based on fitness"""
    # placeholder for now: return copies of the population unchanged
    return [genome.copy() for genome in population] # returning copies to prevent accidental mutation of the og population
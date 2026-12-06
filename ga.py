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


def crossover(parent1, parent2, rng=None):
    """Mixing two parent genomes by flipping a 50/50 coin for each weight"""
    if rng is None:
        rng = np.random.default_rng()
    # we create a boolean array of the same shape as the genome, where each value is True with 50% probability. 
    # Then we use np.where to select values from parent1 where the boolean is True, 
    # and from parent2 where it is False.
    from_parent1 = rng.random(parent1.shape) < 0.5
    return np.where(from_parent1, parent1, parent2)

def mutate(genome, mutation_rate=0.2, mutation_size=0.1, rng=None):
    """Adding small random bell-curve nudges to some of the weights"""
    if rng is None:
        rng = np.random.default_rng()
    child = genome.copy()
    # roll a number for each weight, if it is less than mutation_rate, we will nudge that weight
    to_mutate = rng.random(child.shape) < mutation_rate
    nudges = rng.normal(0.0, mutation_size, size=child.shape)
    child[to_mutate] += nudges[to_mutate] # boolean indexing allows us to only add the nudges to the weights that were selected for mutation
    return child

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
    if rng is None:
        rng = np.random.default_rng()

    # only carry elites over when selection is on, otherwise the control would still evolve
    if use_selection:
        next_pop = get_elites(population, fitness, min(elitism, len(population)))
    else:
        next_pop = []

    # fill the rest of the new generation with children
    while len(next_pop) < len(population):
        parent1 = select_parent(population, fitness, tournament_size, use_selection, rng)
        parent2 = select_parent(population, fitness, tournament_size, use_selection, rng)
        child = crossover(parent1, parent2, rng)
        child = mutate(child, mutation_rate, mutation_size, rng)
        next_pop.append(child)

    return next_pop
"""Genetic algorithm that evolves the agents' starting weights"""

import numpy as np

from shared import GENOME_SHAPE


def random_population(n, spread=0.1, rng=None):
    """Making n amount of random starting genomes"""
    # placeholder for now: return n blank (all-zero) genomes
    return [np.zeros(GENOME_SHAPE, dtype=float) for _ in range(n)]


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
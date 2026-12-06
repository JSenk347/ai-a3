import random
import numpy as np
import matplotlib.pyplot as plt

from gridworld import GridWorld
from shared import ACTIONS, FEATURES, GENOME_SHAPE, WORLD_SETTINGS, LIFESPAN
from agent import Agent, live

SEEDS = 30
LIFESPANS = [50, 100, 300, 1000, 3000]

def average_reward(genome, learning, lifespan=LIFESPAN, settings=WORLD_SETTINGS):
    totals = []
    for seed in range(SEEDS):
        random.seed(seed)
        agent = Agent(genome, learning=learning, seed=seed)
        world = GridWorld(**settings)
        totals.append(live(agent, world, lifespan))
    return np.mean(totals)

def instinct_genome():
    genome = np.zeros(GENOME_SHAPE)
    for i, action in enumerate(ACTIONS):
        genome[i, FEATURES.index('hazard_' + action)] = -1
        genome[i, FEATURES.index('wall_' + action)] = -0.5
        genome[i, FEATURES.index('goal_' + action)] = 1
    genome[ACTIONS.index('right'), FEATURES.index('bias')] = 0.1
    genome[ACTIONS.index('down'), FEATURES.index('bias')] = 0.1
    return genome

def reference_points():
    blank = np.zeros(GENOME_SHAPE)
    print('blank, learning off: ', average_reward(blank, learning=False))
    print('blank, learning on: ', average_reward(blank, learning=True))
    print('instinct, learning off: ', average_reward(instinct_genome(), learning=False))
    print('instinct, learning on: ', average_reward(instinct_genome(), learning=True))

def difficulty_check():
    blank = np.zeros(GENOME_SHAPE)
    for size in [5, 6, 8]:
        for hazard in [0.1, 0.2]:
            settings = dict(WORLD_SETTINGS, size=size, hazard_probability=hazard)
            reward = average_reward(blank, learning=True, settings=settings)
            print(f'size {size}, hazard {hazard}: {reward:.2f}')

def reward_per_100_steps(genome, learning, lifespan):
    return 100 * average_reward(genome, learning, lifespan) / lifespan

def lifespan_sweep():
    blank = np.zeros(GENOME_SHAPE)
    on, off = [], []
    for lifespan in LIFESPANS:
        with_learning = reward_per_100_steps(blank, True, lifespan)
        without_learning = reward_per_100_steps(blank, False, lifespan)

        on.append(with_learning)
        off.append(without_learning)
        print(f'lifespan {lifespan}: on {with_learning:.2f}, off {without_learning:.2f}')
    return on, off

def plot_sweep(on, off):
    ceiling = reward_per_100_steps(instinct_genome(), False, LIFESPAN)
    plt.plot(LIFESPANS, on, marker='o', label='blank agent, learning on')
    plt.plot(LIFESPANS, off, marker='o', label='blank agent, learning off')
    plt.axhline(ceiling, linestyle='--', color='gray', label='hand-made instincts')
    plt.xscale('log')
    plt.xlabel('lifespan (steps)')
    plt.ylabel('reward per 100 steps')
    plt.legend(loc=(0.5, 0.6))
    plt.savefig('lifespan_sweep.png', dpi=150)

if __name__ == '__main__':
    reference_points()
    difficulty_check()
    on, off = lifespan_sweep()
    plot_sweep(on, off)

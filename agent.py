import numpy as np
from shared import ACTIONS, GENOME_SHAPE, LIFESPAN, state_to_vector

LEARNING_RATE = 0.05
DISCOUNT_RATE = 0.9
EXPLORATION_RATE = 0.1

class Agent:

    def __init__(self, genome, learning=True, seed=None):
        genome_copy = np.array(genome, dtype=float)
        genome_copy = genome_copy.reshape((GENOME_SHAPE))
        self.weights = genome_copy
        self.learning = learning
        self.rng = np.random.default_rng(seed)

    def q_values(self, state_vector): 
        return self.weights @ state_vector

    def choose_action(self, state_vector):
        if self.rng.random() < EXPLORATION_RATE:
            return self.rng.integers(len(ACTIONS))
        else:
            q_vals = self.q_values(state_vector)
            biggest_index_tied = np.flatnonzero(q_vals == q_vals.max()) 
            return self.rng.choice(biggest_index_tied)

    def update(self, state_vector, action, reward, next_state_vector, done):
        if done:
            target = reward
        else:
            target = reward + DISCOUNT_RATE * self.q_values(next_state_vector).max()
        old_q = self.q_values(state_vector)[action]
        error = target - old_q
        self.weights[action] += LEARNING_RATE * error * state_vector

def live(agent, world, lifespan=LIFESPAN):
    state_vector = state_to_vector(world.reset())
    total_reward = 0

    for _ in range(lifespan):
        action = agent.choose_action(state_vector)
        state, reward = world.step(ACTIONS[action])
        next_state_vector = state_to_vector(state)
        if agent.learning:
            agent.update(state_vector, action, reward, next_state_vector, reward == 1)
        total_reward += reward
        state_vector = next_state_vector

    return total_reward

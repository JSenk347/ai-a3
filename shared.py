"""Constants and helpers every file agrees on"""

import numpy as np

from gridworld import GridWorld

ACTIONS = ['up', 'right', 'down', 'left']

SENSORS = [
    f'{obj}_{direction}'
    for obj in ['wall', 'hazard', 'goal']
    for direction in ACTIONS
]

FEATURES = SENSORS + ['bias']

GENOME_SHAPE = (len(ACTIONS), len(FEATURES))

WORLD_SETTINGS = dict(
    size=5,
    wall_probability=0.2,
    hazard_probability=0.1,
    state_includes_location=False,
    state_includes_sensory=True,
    randomize_each_trial=True,
)

LIFESPAN = 300

def make_world():
    """Return a gridworld with the agreed settings"""
    return GridWorld(**WORLD_SETTINGS)

def state_to_vector(state):
    """Return the state dict as a length-13 array in FEATURES order"""
    return np.array([state[name] for name in SENSORS] + [1], dtype=float)


def weight(genome, action, feature):
    """Return one weight by name, e.g. weight(g, 'right', 'hazard_right')"""
    return genome[..., ACTIONS.index(action), FEATURES.index(feature)]

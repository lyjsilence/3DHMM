"""Simulation design for transition probability recovery."""

import numpy as np

from model import EMISSION, joint


USERS = 12_000
PERIODS = 10
REPLICATIONS = 50

# The axes of H and M are previous state, current parent, current state.
TRUTH = {
    "pi": np.array([0.50, 0.50]),
    "F": np.array([[0.72, 0.23, 0.05], [0.07, 0.28, 0.65]]),
    "N": np.array([[0.78, 0.18, 0.04], [0.15, 0.70, 0.15], [0.04, 0.20, 0.76]]),
    "Q": np.array([[0.95, 0.05], [0.05, 0.95]]),
    "H": np.array(
        [
            [[0.88, 0.10, 0.02], [0.60, 0.27, 0.13]],
            [[0.22, 0.72, 0.06], [0.06, 0.72, 0.22]],
            [[0.13, 0.25, 0.62], [0.02, 0.10, 0.88]],
        ]
    ),
    "M": np.array(
        [
            [[0.90, 0.08, 0.02], [0.80, 0.16, 0.04], [0.65, 0.25, 0.10]],
            [[0.20, 0.76, 0.04], [0.08, 0.84, 0.08], [0.04, 0.76, 0.20]],
            [[0.13, 0.23, 0.64], [0.05, 0.15, 0.80], [0.02, 0.08, 0.90]],
        ]
    ),
    "C": np.array([[0.90, 0.10], [0.10, 0.90]]),
    "E": np.array([[0.94, 0.06], [0.57, 0.43], [0.12, 0.88]]),
    "D": np.array([[0.97, 0.03], [0.68, 0.32], [0.27, 0.73]]),
}


def simulate(replication):
    """Simulate a panel and hold out one user in each block of five."""
    rng = np.random.default_rng(410_000 + replication)
    split = np.random.default_rng(730_000 + replication)
    train = np.ones(USERS, dtype=bool)
    train[5 * np.arange(USERS // 5) + split.integers(5, size=USERS // 5)] = False

    initial, transition, _ = joint(TRUTH)
    cdf = initial.cumsum()
    transitions = transition.cumsum(axis=1)
    cdf[-1] = transitions[:, -1] = 1.0
    panel = np.empty((USERS, PERIODS, 3), dtype=np.uint8)
    for t in range(PERIODS):
        state = (rng.random((USERS, 1)) > cdf).sum(axis=1)
        for k, (name, (latent, _)) in enumerate(EMISSION.items()):
            panel[:, t, k] = rng.random(USERS) < TRUTH[name][latent[state], 1]
        cdf = transitions[state]
    return panel, train

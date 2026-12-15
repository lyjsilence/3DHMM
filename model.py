"""Joint probabilities and forward-backward counts for the 2 x 3 x 3 HMM."""

import numpy as np
from scipy.sparse import csr_matrix


STATES = (2, 3, 3)
I, S, V = np.indices(STATES).reshape(3, -1)
G, A, P = np.indices((2, 2, 2)).reshape(3, -1)

# Each joint state is a triple (i, s, v). Rows precede columns in time.
INITIAL = {"pi": (I,), "F": (I, S), "N": (S, V)}
TRANSITION = {
    "Q": (I[:, None], I),
    "H": (S[:, None], I, S),
    "M": (V[:, None], S, V),
}
EMISSION = {"C": (I, G), "E": (S, A), "D": (V, P)}


def joint(params):
    """Expand the conditional tables into 18 joint states and 8 outcomes."""
    initial = np.prod([params[k][axes] for k, axes in INITIAL.items()], axis=0)
    transition = np.prod([params[k][axes] for k, axes in TRANSITION.items()], axis=0)
    emission = np.prod(
        [params[k][state[:, None], bit] for k, (state, bit) in EMISSION.items()], axis=0
    )
    return initial, transition, emission


def cell_indices(axes):
    """Map joint counts back to the cells of one conditional table."""
    shape = tuple(axis.max() + 1 for axis in axes)
    cells = np.ravel_multi_index(np.broadcast_arrays(*axes), shape)
    return cells.ravel(), shape


CELLS = {name: cell_indices(axes) for name, axes in {**INITIAL, **TRANSITION}.items()}
for name, (state, _) in EMISSION.items():
    CELLS[name] = cell_indices((state[:, None], np.arange(2)))


def marginal(name, weights):
    cells, shape = CELLS[name]
    return np.bincount(cells, weights.ravel()).reshape(shape)


class Histories:
    """Share forward prefixes and backward suffixes across the nine training dates."""

    def __init__(self, observations):
        codes = observations @ np.array([4, 2, 1])
        periods = codes.shape[1]
        powers = 8 ** np.arange(periods + 1)
        histories, counts = np.unique(codes @ powers[:-1], return_counts=True)
        self.frequency = counts.astype(float)

        # The earliest date is the least significant base-eight digit.
        prefix = [np.unique(histories % p, return_inverse=True) for p in powers[1:]]
        suffix = [np.unique(histories // p, return_inverse=True) for p in powers[:-1]]
        self.left = [keys // powers[t] for t, (keys, _) in enumerate(prefix)]
        self.right = [keys % 8 for keys, _ in suffix]
        self.outcomes = [np.eye(8)[labels] for labels in self.left]
        self.prev = []
        self.suffix_parent = []
        self.links = []
        for t in range(periods - 1):
            self.prev.append(np.searchsorted(prefix[t][0], prefix[t + 1][0] % powers[t + 1]))
            self.suffix_parent.append(np.searchsorted(suffix[t + 1][0], suffix[t][0] // 8))
            # Each full history links one prefix to one suffix at this split.
            row, col = prefix[t][1], suffix[t + 1][1]
            order = np.lexsort((col, row))
            links = csr_matrix((np.ones(len(row)), (row, col)))
            self.links.append((links, order))

    def expectation(self, params):
        initial, transition, emission = joint(params)
        emission = np.ascontiguousarray(emission.T)
        forward = [initial * emission[self.left[0]]]
        for labels, parent in zip(self.left[1:], self.prev):
            forward.append(emission[labels] * (forward[-1] @ transition)[parent])

        prob = forward[-1].sum(axis=1)
        ll = np.log(prob) @ self.frequency
        weight = self.frequency / prob
        gamma = forward[-1] * weight[:, None]
        observed = gamma.T @ self.outcomes[-1]
        pairs = np.zeros_like(transition)
        backward = emission[self.right[-1]]
        reverse = np.ascontiguousarray(transition.T)
        for t in reversed(range(len(self.links))):
            links, order = self.links[t]
            links.data[:] = weight[order]
            future = links @ backward
            pairs += forward[t].T @ future
            gamma = forward[t] * (future @ reverse)
            observed += gamma.T @ self.outcomes[t]
            if t:
                backward = emission[self.right[t]] * (backward @ reverse)[self.suffix_parent[t]]

        start = gamma.sum(axis=0)
        pairs *= transition
        counts = {key: marginal(key, start) for key in INITIAL}
        counts.update({key: marginal(key, pairs) for key in TRANSITION})
        triples = observed.reshape(-1, 2, 2, 2)
        counts["C"] = marginal("C", triples.sum(axis=(2, 3)))
        counts["E"] = marginal("E", triples.sum(axis=(1, 3)))
        counts["D"] = marginal("D", triples.sum(axis=(1, 2)))
        return ll, counts

"""Maximum likelihood estimation with five starting points."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from model import CELLS, EMISSION, INITIAL, TRANSITION, Histories


STARTS = (("random", 2), ("random", 8), ("random", 1024), ("sticky", 1), ("behavioral", 0))


def initialize(train, strategy, seed):
    """Draw initial, transition and emission rows in layer order."""
    rng = np.random.default_rng(seed)
    params = {}
    for layer in zip(INITIAL, TRANSITION, EMISSION):
        for key in layer:
            shape = CELLS[key][1]
            params[key] = rng.dirichlet(np.full(shape[-1], 2.0), size=shape[:-1])

    if strategy in ("sticky", "behavioral"):
        for key in TRANSITION:
            table = params[key]
            stay = np.eye(len(table))
            if table.ndim == 3:
                stay = stay[:, None, :]
            params[key] = 0.45 * table + 0.55 * stay
    if strategy == "behavioral":
        rng = np.random.default_rng(seed)
        for k, key in enumerate(EMISSION):
            size = len(params[key])
            rate = train[:, :, k].mean()
            center = np.log(rate / (1 - rate))
            logits = center + np.linspace(-2.4, 2.4, size) + rng.normal(0, 0.3, size)
            p = 1 / (1 + np.exp(-logits))
            params[key] = np.column_stack((1 - p, p))
    return params


def em(histories, params, max_iter, ll_tol, step_tol=None):
    """Update each row from its expected counts until the stopping criteria hold."""
    ll, counts = histories.expectation(params)
    for _ in range(max_iter):
        change = 0.0
        for key, row in counts.items():
            updated = row / row.sum(axis=-1, keepdims=True)
            if step_tol is not None:
                change = max(change, np.abs(params[key] - updated).max())
            params[key] = updated
        previous = ll
        ll, counts = histories.expectation(params)
        gain = (ll - previous) / abs(previous)
        if -1e-10 <= gain <= ll_tol and (step_tol is None or change <= step_tol):
            return ll, True
    return ll, False


def refine(histories, params, n):
    """Optimize the observed log likelihood with one reference category per row."""
    shapes = {key: p[..., :-1].shape for key, p in params.items()}
    cuts = np.cumsum([np.prod(shape) for shape in shapes.values()])[:-1]
    logs = [np.log(np.maximum(p, 1e-14)) for p in params.values()]
    x0 = np.concatenate([(x[..., :-1] - x[..., -1:]).ravel() for x in logs])

    def unpack(x):
        tables = {}
        for (key, shape), values in zip(shapes.items(), np.split(x, cuts)):
            logits = np.zeros((*shape[:-1], shape[-1] + 1))
            logits[..., :-1] = values.reshape(shape)
            tables[key] = softmax(logits, axis=-1)
        return tables

    def objective(x):
        tables = unpack(x)
        ll, counts = histories.expectation(tables)
        gradient = []
        for key, p in tables.items():
            c = counts[key]
            score = c - c.sum(axis=-1, keepdims=True) * p
            gradient.append(score[..., :-1].ravel())
        return -ll / n, -np.concatenate(gradient) / n

    result = minimize(
        objective,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 350, "ftol": 1e-12, "gtol": 1e-7, "maxcor": 25},
    )
    return unpack(result.x)


def fit(train):
    histories = Histories(train)
    screened = []
    for strategy, seed in STARTS:
        params = initialize(train, strategy, seed)
        ll, _ = em(histories, params, max_iter=800, ll_tol=1e-6)
        screened.append((ll, params))

    # Refine the two best starts. Continue only if neither passes verification.
    candidates = []
    for _, params in sorted(screened, key=lambda item: item[0], reverse=True):
        params = refine(histories, params, train.shape[0] * train.shape[1])
        ll, verified = em(histories, params, max_iter=350, ll_tol=1e-9, step_tol=5e-5)
        candidates.append((verified, ll, params))
        if len(candidates) >= 2 and any(item[0] for item in candidates):
            break
    # Prefer a verified fit, then rank by training log likelihood.
    verified, ll, params = max(candidates, key=lambda item: item[:2])
    return params, ll, verified

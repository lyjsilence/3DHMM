"""Generate data, estimate the model, or draw the recovery figure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dgp import REPLICATIONS, simulate
from recovery import align, mean_estimates, plot_recovery, save_estimates
from train import fit


DATA = Path("data")
RESULTS = Path("results")


def generate(rep):
    panel, train = simulate(rep)
    np.savez(DATA / f"panel_{rep:02d}.npz", panel=panel, train=train)


def estimate(rep):
    with np.load(DATA / f"panel_{rep:02d}.npz") as data:
        train = data["panel"][data["train"], :-1]
    with threadpool_limits(limits=1):
        params, ll, verified = fit(train)
    print(f"Replication {rep:02d}   LL = {ll:.4f}   verified = {verified}", flush=True)
    return rep, align(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["generate", "run", "aggregate"])
    parser.add_argument("--num-reps", type=int, default=REPLICATIONS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--input", type=Path, default=RESULTS / "estimates.csv")
    args = parser.parse_args()

    reps = range(args.num_reps)
    if args.mode == "generate":
        DATA.mkdir(exist_ok=True)
        for rep in reps:
            generate(rep)
        return

    RESULTS.mkdir(exist_ok=True)
    if args.mode == "run":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            estimates = list(pool.map(estimate, reps))
        save_estimates(RESULTS / "estimates.csv", estimates)
    else:
        plot_recovery(mean_estimates(args.input), RESULTS / "recovery.png")


if __name__ == "__main__":
    main()

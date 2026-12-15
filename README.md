# 3DHMM

Simulation code for recovering transition probabilities in a three-dimensional
hidden Markov model with two category preference states, three engagement
propensity states and three purchase propensity states.

## Requirements

Python 3.12, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.9.2 and threadpoolctl 3.5.0.

```bash
python -m pip install -r requirements.txt
```

Run all commands from the repository root. To redraw the figure from the
50 original replications, go directly to [Step 3](#3-aggregate-results).

## Repository structure

```text
dgp.py                    Generating probabilities, simulation and user split
model.py                  Joint state probabilities and forward-backward recursion
train.py                  Initialization, EM and L-BFGS refinement
recovery.py               State alignment, aggregation and heatmaps
run.py                    Command-line entry point
reference/estimates.csv   Aligned transition probabilities from 50 replications
reference/recovery.png    Recovery figure
```

## 1. Generate simulation data

Each replication follows 12,000 users for 10 periods. Each user generates
three binary observations per period. One user in each block of five is held
out, leaving 9,600 training users and 2,400 test users.

```bash
python run.py --mode generate --num-reps 50
```

Replication `r` uses seed `410000 + r` for the panel and `730000 + r` for
the split, with `r` running from 0 to 49. Each file in `data/` contains the
observations and a training mask.

## 2. Run the experiments

Fit the correctly specified 2 × 3 × 3 model to the first nine periods of the
training users. The last period and the test users are excluded from fitting
and model selection.

```bash
python run.py --mode run --num-reps 50 --workers 4
```

EM screens five starting points for up to 800 iterations each. L-BFGS refines
the two with the highest training log likelihoods for up to 350 iterations.
The final EM check allows 350 iterations and requires both a relative
log likelihood gain of at most 1e-9 and a maximum probability change of at most 5e-5.
If neither fit passes, the remaining starts are refined in order until one
passes. The verified fit with the highest training log likelihood is retained.
If none passes, the best training fit is retained and flagged in the console.

For each fit, the code checks all 72 state permutations and selects the one
that minimizes the sum of squared errors across all nine probability tables.
It saves the 49 aligned transition probabilities per replication in
`results/estimates.csv`. State indices start at zero.

## 3. Aggregate results

To average the estimates from Step 2 and save `results/recovery.png`, run

```bash
python run.py --mode aggregate
```

To reproduce the figure below directly from the original unrounded estimates, run

```bash
python run.py --mode aggregate --input reference/estimates.csv
```

The original fits used both CPUs and GPUs. The training code here runs on
CPU. Floating-point differences during optimization can lead to differences
in newly fitted estimates.

**Recovery of transition probabilities under the correctly specified 2 × 3 × 3 model.**

![Ground truth and mean estimates of Q, H and M over 50 replications](reference/recovery.png)

Rows give the previous state and columns give the current state. Panel (a)
shows category transitions. Panels (b) and (c) show engagement transitions
conditional on current category preference. Panels (d)–(f) show purchase
transitions conditional on current engagement propensity.

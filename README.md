# 3DHMM

Simulation code for _Learning User Preference Progressions on Digital Platforms: A Dynamic
Preference Learning Model_

## Requirements

Python 3.12, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.9.2 and threadpoolctl 3.5.0.

```bash
python -m pip install -r requirements.txt
```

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

Each replication follows 12,000 users for 10 periods. 

Each user generates three binary observations per period. 

One user in each block of five is held out, leaving 9,600 training users and 2,400 test users.

```bash
python run.py --mode generate --num-reps 50
```

## 2. Run the experiments

Fit the correctly specified model to the first nine periods of the
training users. 

```bash
python run.py --mode run --num-reps 50 --workers 4
```

## 3. Aggregate results

To average the estimates from Step 2 and save `results/recovery.png`, run

```bash
python run.py --mode aggregate
```

To reproduce the figure below directly from the original unrounded estimates, run

```bash
python run.py --mode aggregate --input reference/estimates.csv
```


**Recovery of transition probabilities under the correctly specified 2 × 3 × 3 model.**

![Ground truth and mean estimates of Q, H and M over 50 replications](reference/recovery.png)

Rows give the previous state and columns give the current state. Panel (a)
shows category transitions. Panels (b) and (c) show engagement transitions
conditional on current category preference. Panels (d)–(f) show purchase
transitions conditional on current engagement propensity.

# COMP 3625 Assignment 3: the Baldwin effect

We used a genetic algorithm to evolve the starting weights of Q-learning agents in a 5x5 gridworld. The goal for this assignment is to test whether the behaviour that was observed in early generations learned during their lifetime eventually shows up in the later generations in the genome at birth, that very principle is the Baldwin effect. 


Our main results (50 agents, 200 generations, 10 seeds) are saved in
`results/main_50x200/`, and the figures and summary table are in
`figures/main_50x200/`. The write-up is in `abstract.md` and each group member's
work is listed in `contributions.md`.


## How it works

1. `shared.py` keeps the shared settings in one place: the four moves
   (`up`, `right`, `down`, `left`), the 13 features (12 neighbour sensors plus a
   bias), the 4x13 genome shape, the 300-step lifespan, and the 5x5 gridworld
   settings (sensory-only, randomized every trial).
2. `agent.py` runs one agent's life. It starts from a copy of its birth genome,
   uses linear Q-learning to update its own weights when learning is on, and
   returns its total reward over 300 steps as fitness.
3. `ga.py` builds the next generation from the parents' birth weights (never
   their learned weights, so it is not Lamarckian, which is a "shortcut" and "cheats" the Baldwin effect, by writing the parent's learned skills directly into the child's birth genome). It uses elitism, tournament selection, uniform crossover, and Gaussian mutation. When selection is turned
   off for the control run, elitism is turned off too.
4. `experiment.py` runs the generation loop across our three conditions
   (`baldwin` (ga + learning), `ga_only`, and `no_selection`), scores each birth genome with
   learning off for the newborn test, and saves one `.npz` file per seed.
5. `analysis.py` reads the saved `.npz` files, tracks five traits at birth and
   at end of life, checks which traits were learned and absorbed, and saves the
   figures and `trait_summary.csv`.


## Experiment setup

| Setting | Value |
|---|---|
| Conditions | `baldwin` (GA + learning), `ga_only` (GA, learning off), `no_selection` (learning, random parents) |
| Main run | 50 agents x 200 generations, 10 seeds per condition (`results/main_50x200/`) |
| Pilot run | 25 agents x 100 generations, 10 seeds per condition (`results/pilot_25x100/`) |
| Lifespan | 300 steps (with a separate lifespan sweep in `results/lifespan_sweep/`) |
| GA defaults | `tournament_size=3`, `mutation_rate=0.2`, `mutation_size=0.1`, `elitism=2` |

## Files

| File / Folder | What it does |
|---|---|
| `gridworld.py` | Provided gridworld environment (has not been modified/changed in any way) |
| `shared.py` | Shared constants and settings to maintain consistency and to be able to connect all of the different parts cleanly and modularly |
| `agent.py` | Linear Q-learning agent (`Agent`) and lifetime loop (`live`) |
| `ga.py` | Genetic algorithm (two main functions: `random_population`, `next_generation`) |
| `experiment.py` | Generation loop, conditions, newborn test, and `.npz` file saving/loading |
| `analysis.py` | Trait measurements, Baldwin classification, CSV summary, and figure plotting |
| `calibration.py` | World difficulty check and blank-agent lifespan sweep (`lifespan_sweep.png`) |
| `ga_settings_check.py` | Checking different mutation and tournament size settings to check GA performance |
| `run_jordan.py`, `run_joseph.py`, `run_darren.py`, `run_mussa.py` | Each member's share of the 30 main runs |
| `run_lifespan.py` | Runs the lifespan sweep experiment |
| `fake_results.py` | Generates synthetic results files used to test `analysis.py` independently |
| `test_ga.py` | Standalone test file for `ga.py` using a simple toy fitness problem |
| `test_experiment.py` | Tests for `experiment.py` |
| `test_analysis.py` | Tests for `analysis.py` |
| `results/` | Saved `.npz` outputs for `main_50x200/`, `pilot_25x100/`, and `lifespan_sweep/` |
| `figures/` | Generated plots and `trait_summary.csv` for each results folder |
| `abstract.md` | 300-word abstract and figure captions |
| `contributions.md` | Breakdown of each group member's work |


## Requirements

Install all libraries needed for this project by running the following command:

```bash
pip install -r requirements.txt
```

## How to run

Run these from the repository folder.

Regenerate the summary table and figures from the saved 50x200 results
(writes to `figures/main_50x200/`):

```bash
python analysis.py
```

Rerun the main experiment from scratch (30 runs, split between the four of us;
each script skips runs already saved in `results/main_50x200/`):

```bash
python run_jordan.py
python run_joseph.py
python run_darren.py
python run_mussa.py
```

Run the lifespan sweep (baldwin at lifespans 100 and 600, 5 seeds each, in parallel)
and draw `figures/lifespan_sweep/fig3b_lifespan_sweep.png`:

```bash
python run_lifespan.py
```

Run the tests:

```bash
python test_ga.py
python test_experiment.py
python test_analysis.py
```

"""Mussa's share of the main run: no_selection seeds 6-9 and ga_only seeds 5-9 (about 8 min).

Run from the repo folder with: python run_mussa.py
Results go to results/main_50x200/. If it stops partway, run it again: finished runs are skipped.
"""

from experiment import run_jobs

JOBS = [('no_selection', seed) for seed in range(6, 10)] + [('ga_only', seed) for seed in range(5, 10)]

if __name__ == '__main__':
    run_jobs(JOBS)

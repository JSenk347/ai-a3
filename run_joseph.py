"""Joseph's share of the main run: baldwin seeds 6-9 and ga_only seeds 0-4 (about 8 min).

Run from the repo folder with: python run_joseph.py
Results go to results/main_50x200/. If it stops partway, run it again: finished runs are skipped.
"""

from experiment import run_jobs

JOBS = [('baldwin', seed) for seed in range(6, 10)] + [('ga_only', seed) for seed in range(0, 5)]

if __name__ == '__main__':
    run_jobs(JOBS)

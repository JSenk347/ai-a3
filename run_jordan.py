"""Jordan's share of the main run: baldwin seeds 0-5 (about 7 min).

Run from the repo folder with: python run_jordan.py
Results go to results/main_50x200/. If it stops partway, run it again: finished runs are skipped.
"""

from experiment import run_jobs

JOBS = [('baldwin', seed) for seed in range(0, 6)]

if __name__ == '__main__':
    run_jobs(JOBS)

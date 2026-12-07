# Abstract

We test whether behaviours learned during an agent's lifetime later appear in the genome (the Baldwin effect). A genetic algorithm evolves the starting 4x13 weights (four actions by twelve local sensors plus a bias) of linear Q-learning agents in a 5x5 sensory-only gridworld (wall probability 0.2, hazard probability 0.1) re-randomized every trial, so useful instincts must be general.

Before the main run, 30-seed calibration showed the task leaves room for evolution: a blank learner beat no learning (-0.2 vs. -13.3 reward over 300 steps) but stayed far below hand-written instincts (16.1), even at ten times the lifespan. Our GA breeds only parents' birth weights so learned weights are never inherited (non-Lamarckian). It uses tournament selection (size 3), uniform crossover, Gaussian mutation (size 0.1, chosen from a 5-seed check), and elitism (2).

We ran 10 seeds of 50 agents for 200 generations across three conditions: GA with learning (`baldwin`), GA without learning (`ga_only`), and learning without selection (`no_selection`), testing newborn scores with learning off in the same worlds. Over the last 10 generations, `baldwin` averaged 11.00 +/- 1.34 fitness, above `ga_only` (4.97 +/- 8.17) and `no_selection` (-2.82 +/- 1.57). Newborn scores rose from -13.82 to 2.24 in `baldwin` (vs. -13.89 without selection), though they did not beat `ga_only` (4.97).

Under pre-registered cut-offs frozen before the 200-generation run, we found a selective Baldwin effect led by wall avoidance: learned early (+0.017 in generations 0 to 2) and absorbed by generation 52 well above drift and `ga_only` (birth 0.816 vs. 0.510, p = 0.003). Goal attraction also passed (onset generation 53, +0.016), but `ga_only` reached a similar level (0.377 vs. 0.290, p = 0.57). Down-right bias was purely evolved (1.716, onset 24), hazard avoidance narrowly missed the 0.015 learning cut-off (0.0148, birth 0.448), and wall following showed no clear effect in `baldwin`.

## Figures

![Fitness per generation](figures/fig1_fitness.png)

**Figure 1.** Mean fitness per generation across 10 seeds (+/- 1 SD, 50 agents) for GA with learning (`baldwin`), GA only (`ga_only`), and learning with no selection (`no_selection`). Combining learning with evolution reaches 11.00 +/- 1.34 over the last 10 generations, beating both controls with much lower variance.

![Wall avoidance at birth and end of life](figures/fig2_baldwin_trait.png)

**Figure 2.** Wall avoidance across 200 generations (10-seed mean +/- 1 SD). Left: in `baldwin`, end-of-life weights (dashed) start above birth weights (solid) in early generations before birth weights catch up. Right: at birth, `baldwin` climbs to 0.816 over the last 10 generations, clearly above `ga_only` (0.510, p = 0.003), while `no_selection` stays near 0.044.

![All five traits and absorption order](figures/fig4_trait_absorption_order.png)

**Figure 3.** Birth and end-of-life trajectories for all five traits across 10 seeds (+/- 1 SD) and the order in which absorbed traits cleared the `no_selection` drift bound. Wall avoidance (gen 52) is the strongest Baldwin result; goal attraction (gen 53) passed the frozen rule but stayed close to `ga_only`, down-right bias (gen 24) was purely evolved, hazard avoidance (gen 44, early learning 0.0148) narrowly missed the 0.015 cut-off, and wall following showed no clear effect in `baldwin`. Half-max marks the first crossing of 50% of the final birth value, whereas onset requires staying above the drift bound for three consecutive generations, which is why goal attraction's half-max (gen 32) appears before its onset (gen 53).

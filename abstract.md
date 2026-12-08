# Abstract

> DRAFT SCAFFOLD. Every `[TBD]` is a number or finding that must come from the real 10-seed run
> (`python3 analysis.py --results results/main_50x200 --out figures/main_50x200`). Do not fill any of them from the fake data.
> Each teammate adds their own two sentences and caption. Joseph trims the whole thing to 300 words.

We test whether behaviour that early generations learn later appears in the genome (the Baldwin effect).
A genetic algorithm evolves the starting weights of linear Q-learning agents in a 5x5 gridworld with walls
and hazards (hazard probability 0.1) that is re-randomized every trial. The agents see only their four
neighbouring cells, so a location table cannot help and useful instincts must be general. The genome is a
4 x 13 weight matrix (four moves, twelve sensors plus a bias). Fitness is the total reward over a lifespan of
300 steps. Children inherit the parents' starting weights, never the learned ones, so the setup is not
Lamarckian.

We compared three conditions over 10 seeds each: GA with lifetime learning, GA with learning switched off, and
learning with no selection (parents chosen at random), which shows how far a trait drifts by chance.
[TBD: Jordan, one or two sentences on the main run and newborn test.]

To look for the effect, we compared five traits (hazard avoidance, goal attraction, wall avoidance, down-right
bias, wall following) at birth and at the end of life in every generation. A trait counts as absorbed when its
birth value in the last five generations is above the drift seen without selection, and as learned when one
life raised it by at least 0.08 in the first three generations. [TBD: which traits were Baldwin-like, which
were purely evolved, which were learned but never absorbed, and the generation at which each reached the genome.
Report traits that were not Baldwin as plainly as those that were.] [TBD: fitness of GA with learning versus
GA only versus learning only, with the seed spread.]

## Calibration and lifespan (Darren)

Before the main run we checked that the world is hard enough for evolution to matter: on the 5x5 sensory-only gridworld with hazard probability 0.1, a blank agent scored -13.3 over a 300-step life with learning off and -0.2 with learning on, while a hand-written set of instincts scored 16.1 (means over 30 seeds). Giving the blank learner ten times the lifespan only raised it from -0.06 to 0.32 reward per 100 steps, against 5.4 for the instincts, so learning alone cannot solve this world and there is room for the genome to help.

![Lifespan sweep](lifespan_sweep.png)

**Figure.** Reward per 100 steps for a blank agent (all-zero genome) at lifespans from 50 to 3000 steps, averaged over 30 seeds. Learning lifts the agent well above the same agent with learning off at every lifespan, but even the longest life stays far below a hand-written instinct policy (dashed line).


## GA and settings check (Mussa)

We evolve each generation's starting 4x13 weights using tournament selection, uniform crossover, Gaussian mutation and elitism, passing only birth weights to the next generation (not what the parent has learned) and disabling both selection and elitism in our no-selection control. Testing mutation sizes (0.02, 0.1, 0.5) and tournament sizes (2, 3, 7) on a 4x13 target task over 5 seeds showed that `mutation_size=0.1` worked best (-0.082 at tournament size 3, versus -0.667 for 0.02 and -0.224 for 0.5), so we kept `mutation_size=0.1` and `tournament_size=3` to balance steady progress with population diversity as opposed to having values too small and/or values to big.

## Figures

**Figure 1. Fitness per generation.** Mean total reward over one life for GA with learning, GA only, and
learning with no selection. Lines are means across 10 seeds and bands are ± 1 SD. [TBD: one sentence on what
separates the conditions.]
File: `figures/main_50x200/fig1_fitness.png`

**Figure 2. [TBD: trait name] at birth and at end of life.** Left: for GA with learning, the trait in the
genome (solid) and after one life of learning (dashed), per generation. The gap between them is what a life
adds. Right: the trait at birth under all three conditions, where learning-only shows drift without selection.
Lines are means across 10 seeds and bands are ± 1 SD. [TBD: one sentence stating whether the gap closes
because the birth value rises.]
File: `figures/main_50x200/fig2_baldwin_trait.png`

**Figure 3. Newborn score per generation.** Reward earned by each generation's birth genome with learning
switched off, for the three conditions. A rise here means the GA is building useful behaviour into the genome,
but on its own it does not show that the behaviour was learned first. Means across 10 seeds, bands ± 1 SD.
[TBD: or use `figures/lifespan_sweep/fig3b_lifespan_sweep.png` if the sweep is clearer.]
File: `figures/main_50x200/fig3_newborn_score.png`

**Supplementary (if space allows). All five traits and the order they reached the genome.** One panel per
trait, plus a timeline of the generation at which each absorbed trait first rose above the drift bound.
File: `figures/main_50x200/fig4_trait_absorption_order.png`

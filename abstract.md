# Abstract

> DRAFT SCAFFOLD. Every `[TBD]` is a number or finding that must come from the real 10-seed run
> (`python3 analysis.py --results results --out figures`). Do not fill any of them from the fake data.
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
[TBD: Darren, one or two sentences on difficulty calibration and the lifespan sweep.]
[TBD: Mussa, one or two sentences on the GA settings check.]
[TBD: Jordan, one or two sentences on the main run and newborn test.]

To look for the effect, we compared five traits (hazard avoidance, goal attraction, wall avoidance, down-right
bias, wall following) at birth and at the end of life in every generation. A trait counts as absorbed when its
birth value in the last five generations is above the drift seen without selection, and as learned when one
life raised it by at least 0.08 in the first three generations. [TBD: which traits were Baldwin-like, which
were purely evolved, which were learned but never absorbed, and the generation at which each reached the genome.
Report traits that were not Baldwin as plainly as those that were.] [TBD: fitness of GA with learning versus
GA only versus learning only, with the seed spread.]

## Figures

**Figure 1. Fitness per generation.** Mean total reward over one life for GA with learning, GA only, and
learning with no selection. Lines are means across 10 seeds and bands are ± 1 SD. [TBD: one sentence on what
separates the conditions.]
File: `figures/fig1_fitness.png`

**Figure 2. [TBD: trait name] at birth and at end of life.** Left: for GA with learning, the trait in the
genome (solid) and after one life of learning (dashed), per generation. The gap between them is what a life
adds. Right: the trait at birth under all three conditions, where learning-only shows drift without selection.
Lines are means across 10 seeds and bands are ± 1 SD. [TBD: one sentence stating whether the gap closes
because the birth value rises.]
File: `figures/fig2_baldwin_trait.png`

**Figure 3. Newborn score per generation.** Reward earned by each generation's birth genome with learning
switched off, for the three conditions. A rise here means the GA is building useful behaviour into the genome,
but on its own it does not show that the behaviour was learned first. Means across 10 seeds, bands ± 1 SD.
[TBD: or use `figures/fig3b_lifespan_sweep.png` if the sweep is clearer.]
File: `figures/fig3_newborn_score.png`

**Supplementary (if space allows). All five traits and the order they reached the genome.** One panel per
trait, plus a timeline of the generation at which each absorbed trait first rose above the drift bound.
File: `figures/fig4_trait_absorption_order.png`

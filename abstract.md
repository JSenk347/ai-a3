# Abstract
We tested to see if we could elicit the Baldwin effect, which is whether agents' learned behaviour is later absorbed into their genome. The genetic algorithm (GA) evolved the starting weights of linear Q-learning agents in a 5x5 grid-world with walls and hazards, randomized each trial, and a goal. Agents only sense their four neighbouring cells, and have 4 x 13 weight matrices comprising their genomes (four moves; wall, hazard and goal sensors in each direction, plus bias). Fitness is the total reward over a 300-step life. Children inherit their parents' starting weights, not their learned ones.

We ran three experiments, 10 seeds each, of 50 agents over 200 generations: GA with learning, pure GA, and learning with no selection (random parents). The last condition measures how far a trait drifts just by chance. We compared each agent's weights at birth and at the end of life, for 5 behavioural traits. A trait was exhibiting the Baldwin effect if a single lifetime of learning raised it in early generations and its value at birth rose later above the drift bound.

Wall avoidance demonstrated the clearest Baldwin effect. It was learned early, and by the last generations its value at birth reached 0.82, well above the drift bound of 0.25 and higher than GA alone (0.51). This finding indicates learning sped up the wall avoidance trait absorption. Goal attraction was also absorbed. Hazard avoidance and a down-right bias were purely evolved (hazard's learning effect fell just below our threshold), and wall following was neither learned nor evolved. GA with learning reached the highest, most stable fitness. A lifespan sweep (100, 300, 600 steps) showed that shorter lives shifted performance from learning to instinct.

## Figures

![Figure 1. Fitness per generation](figures/main_50x200/fig1_fitness.png)
**Figure 1. Fitness per generation.** Mean total reward over one life for GA with learning, GA only, and learning with no selection. Lines are means across 10 seeds and bands are +/- 1 SD. GA with learning climbs steadily and stays highest. GA alone is lower and noisier, and learning without selection stays flat near zero.

![Figure 2. Wall avoidance at birth and at end of life](figures/main_50x200/fig2_baldwin_trait.png)
**Figure 2. Wall avoidance at birth and at end of life.** Left: for GA with learning, the trait in the genome (solid) and after one life of learning (dashed), per generation. Right: the trait at birth under all three conditions. Lines are means across 10 seeds and bands are +/- 1 SD. Learning adds wall avoidance in early generations, and the birth value then rises past it, reaching 0.82 against 0.51 for GA alone, while learning-only stays near zero.

![Figure 3. Lifespan sweep](figures/lifespan_sweep/fig3b_lifespan_sweep.png)
**Figure 3. Lifespan sweep.** Fitness and newborn score (learning off), left, and wall avoidance at birth and at end of life, right, averaged over the last 10 generations of GA with learning at lifespans of 100, 300 and 600 steps (mean ± SD; 5 seeds at 100 and 600, the 10-seed main run at 300). With shorter lives, newborns score nearly as well as learners, so more of the behaviour is innate.

![Supplementary. All five traits and the order they reached the genome](figures/main_50x200/fig4_trait_absorption_order.png)
Supplementary. All five traits and the order they reached the genome. One panel per trait, plus a timeline of the generation at which each absorbed trait first rose above the drift bound.

![Supplementary. Newborn score per generation](figures/main_50x200/fig3_newborn_score.png)
Supplementary. Newborn score per generation. Reward earned by each generation's birth genome with learning switched off, for the three conditions. A rise here means the GA is building useful behaviour into the genome, but on its own it does not show that the behaviour was learned first. Means across 10 seeds, bands +/- 1 SD.
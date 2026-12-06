# Abstract

Draft. Each person adds two sentences and a caption for their own experiment, then Joseph edits it down to 300 words.

## Calibration and lifespan (Darren)

Before the main run we checked that the world is hard enough for evolution to matter: on the 5x5 sensory-only gridworld with hazard probability 0.1, a blank agent scored -13.3 over a 300-step life with learning off and -0.2 with learning on, while a hand-written set of instincts scored 16.1 (means over 30 seeds). Giving the blank learner ten times the lifespan only raised it from -0.06 to 0.32 reward per 100 steps, against 5.4 for the instincts, so learning alone cannot solve this world and there is room for the genome to help.

![Lifespan sweep](lifespan_sweep.png)

**Figure.** Reward per 100 steps for a blank agent (all-zero genome) at lifespans from 50 to 3000 steps, averaged over 30 seeds. Learning lifts the agent well above the same agent with learning off at every lifespan, but even the longest life stays far below a hand-written instinct policy (dashed line).


## GA and settings check (Mussa)

We evolve each generation's starting 4x13 weights using tournament selection, uniform crossover, Gaussian mutation and elitism, passing only birth weights to the next generation (not what the parent has learned) and disabling both selection and elitism in our no-selection control. Testing mutation sizes (0.02, 0.1, 0.5) and tournament sizes (2, 3, 7) on a 4x13 target task over 5 seeds showed that `mutation_size=0.1` worked best (-0.082 at tournament size 3, versus -0.667 for 0.02 and -0.224 for 0.5), so we kept `mutation_size=0.1` and `tournament_size=3` to balance steady progress with population diversity as opposed to having values too small and/or values to big.
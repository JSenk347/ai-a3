# Abstract

Draft. Each person adds two sentences and a caption for their own experiment, then Joseph edits it down to 300 words.

## Calibration and lifespan (Darren)

Before the main run we checked that the world is hard enough for evolution to matter: on the 5x5 sensory-only gridworld with hazard probability 0.1, a blank agent scored -13.3 over a 300-step life with learning off and -0.2 with learning on, while a hand-written set of instincts scored 16.1 (means over 30 seeds). Giving the blank learner ten times the lifespan only raised it from -0.06 to 0.32 reward per 100 steps, against 5.4 for the instincts, so learning alone cannot solve this world and there is room for the genome to help.

![Lifespan sweep](lifespan_sweep.png)

**Figure.** Reward per 100 steps for a blank agent (all-zero genome) at lifespans from 50 to 3000 steps, averaged over 30 seeds. Learning lifts the agent well above the same agent with learning off at every lifespan, but even the longest life stays far below a hand-written instinct policy (dashed line).

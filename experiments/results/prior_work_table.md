# Table 1 — Prior computational approaches to (modular) architectural layout/massing

Characterizations follow the thesis's own positioning of each work. "Learns from feedback" = improves a
policy/model from interaction or data (vs. fixed rules/search). "Hard constraints" = infeasible
configurations are prevented (not merely penalized/filtered after the fact).

| Work | Approach | Learns from feedback? | Multi-objective? | Constraint handling | Key limitation (relative to this work) |
|---|---|---|---|---|---|
| Araghi & Stouffs (2015) | Cellular automata, 3D voxel residential form | No (fixed transition rules) | Partial (accessibility, light baked into rules) | Rules embedded in CA | Deterministic; fixed housing types; no adaptation to new objectives |
| Sharafi et al. (2017) | Unified Matrix Method + Ant Colony Optimization | No (metaheuristic search) | Yes (Pareto, cost) | Encoded in the matrix model | No learning; narrow, problem-specific solution set |
| Zhao et al. (2023) | Wave Function Collapse (tilesets) | No (constraint propagation) | No | Hard (adjacency tiles) | Parametric/enumerative; no reward-driven refinement |
| Ghannad & Lee (2022) | Coupled GAN (CoGAN) + module configurator | Yes (data-driven, supervised) | No (feasibility filter only) | Post-hoc filtering | Needs a dataset; single-story; no objective optimization |
| Liu et al. (2024) | Graph-constrained GAN (GC-GAN) | Yes (data-driven, supervised) | Limited (graph priors) | Graph constraints (soft) | Dataset-dependent; cannot adapt to objectives outside the graph |
| Wang & Snooks (2021) | RL (Deep Q-Learning / PPO), voxel form | Yes (RL) | Partial (growth/structure/connectivity) | Mostly reward-shaped | Pavilion-scale form, not differentiated dwelling units |
| Akizuki et al. (2020) | RL for modular object (block) generation | Yes (RL) | Partial (fabrication/topology) | Reward + geometry | Object-scale; not building massing with circulation |
| Kakooee & Dillenburger (2025) | RL (PPO), laser-wall space partitioning | Yes (RL) | Yes (geometric + topological) | Reward-shaped, image states | Partitioning of a given envelope; not modular unit massing |
| Zhu et al. (2023) | RL for robotic assembly sequencing | Yes (RL) | Task-specific | MDP transition rules | Construction sequencing, not spatial design |
| Hosmer et al. (2020) | WFC (constraint filter) + RL self-play | Yes (RL) | Partial | Hard (WFC filters actions) | Closest precedent; assembly game, not housing massing/units |
| **This work** | **RL (PPO/MaskablePPO) + CA-constrained voxel env** | **Yes (RL)** | **Yes (built-up + hall ratios + unit compactness)** | **Hard (CA availability + action masking) + soft (reward)** | **— (studies how these design choices govern learnability)** |

**How this work differs (one paragraph for the text):** prior approaches are either non-learning
(CA, WFC, metaheuristics) or data-driven generators (GANs) that need a dataset and only filter
infeasible outputs; the RL-in-architecture works closest to ours (Wang & Snooks, Akizuki, Kakooee &
Dillenburger, Hosmer) target form generation, object/partition layout, or assembly rather than modular
housing massing with explicit dwelling-unit objectives. This work combines a **CA hard-constraint layer
(availability + action masking)** with a **multi-objective architectural reward**, and — its actual
contribution — **isolates how the action-space and invalid-action design determine whether the agent
can learn at all**, including at scale.

# Experimental Setup

- Environment: single-floor voxel grid 1x10x10, MAX_STEPS=400, 2x2 fixed core (random-core study excepted)
- Training budget: 500,000 timesteps/run, 5 seeds [0, 1, 2, 3, 4], 1 parallel envs (DummyVecEnv)
- Evaluation: every 25,000 steps, 5 episodes (stochastic), mean±std over seeds

## Conditions

| Condition | Action space | Invalid handling | Algorithm |
|---|---|---|---|
| `md_penalty` | MultiDiscrete [floor,row,col,type] | constant penalty | PPO |
| `disc_penalty` | flat Discrete (F·R·C·2) | constant penalty | PPO |
| `disc_mask` | flat Discrete (F·R·C·2) | action masking | MaskablePPO |
| `disc_none` | flat Discrete (F·R·C·2) | none (wasted step) | PPO |

## PPO hyperparameters (tuned via Optuna)

| Parameter | Value |
|---|---|
| learning_rate | 0.0001944885765146919 |
| n_steps | 2048 |
| batch_size | 64 |
| n_epochs | 7 |
| gamma | 0.9319124936358779 |
| gae_lambda | 0.9297532043940351 |
| clip_range | 0.3777866340272053 |
| vf_coef | 0.4508595022094132 |
| ent_coef | 0.0005935894798099321 |
| activation_fn | tanh |
| net_arch | [64, 64] |

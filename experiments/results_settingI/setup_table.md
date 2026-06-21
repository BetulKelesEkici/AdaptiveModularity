# Experimental Setting I (Discounted-PBRS failure) — setup

- Environment: single-floor 1x10x10, MAX_STEPS=400, 2x2 fixed core, null invalid handling
- Action space: continuous Box([-1,1]^4), rounded to (floor,row,col,binary type)
- Reward: discounted PBRS gamma*Phi(s')-Phi(s), gamma=0.9319 (= PPO discount; control uses gamma=1)
- Training: 300,000 timesteps, seeds [0, 1, 2, 3, 4], 4 envs (DummyVecEnv), tuned PPO hyperparameters

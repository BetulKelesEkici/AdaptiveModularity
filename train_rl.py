import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import os
from env import BuildingMassingEnv

# Create directories for saving models and logs
models_dir = "models"
logs_dir = "logs"
os.makedirs(models_dir, exist_ok=True)
os.makedirs(logs_dir, exist_ok=True)

def create_env(env_config):
    """Create and wrap the environment with proper preprocessing."""
    env = BuildingMassingEnv(env_config)
    # Wrap environment with Monitor for logging
    env = Monitor(env, logs_dir)
    # Vectorize environment (required by stable-baselines3)
    env = DummyVecEnv([lambda: env])
    # Normalize observations and rewards
    env = VecNormalize(
        env, 
        norm_obs=True,  # Normalize observations
        norm_reward=True,  # Normalize rewards
        clip_obs=10.,
        clip_reward=10.,
    )
    return env

def main():
    # Environment configuration
    env_config = {
        "number_of_floors": 1,
        "number_of_rows": 20,
        "number_of_columns": 20,
        "max_steps": 400
    }

    # Create training environment
    env = create_env(env_config)

    # Create evaluation environment
    eval_env = create_env(env_config)

    # Create the callback for evaluation during training
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{models_dir}/best_model",
        log_path=logs_dir,
        eval_freq=1000,  # Evaluate every 1000 steps
        deterministic=False,
        render=False
    )

    # Initialize the PPO agent
    model = PPO(
        "MlpPolicy",  # Use MLP (Multi-Layer Perceptron) neural network policy
        env,
        verbose=1,
        learning_rate=0.00029380954290444977,
        n_steps=2836,  # Number of steps to run for each environment per update
        batch_size=46,  # Minibatch size
        n_epochs=9,   # Number of epochs when optimizing the surrogate loss
        gamma=0.9006421625345729,    # Discount factor
        gae_lambda=0.9666225693997071,  # Factor for trade-off of bias vs variance for GAE
        clip_range=0.347,  # Clipping parameter for PPO
        # ent_coef=0.01,
        tensorboard_log=logs_dir  # Log directory for tensorboard
    )

    # Train the agent
    TIMESTEPS = 250000
    model.learn(
        total_timesteps=TIMESTEPS,
        callback=eval_callback,
        progress_bar=True
    )

    # Save the final model
    model.save(f"{models_dir}/final_model")

if __name__ == "__main__":
    main()
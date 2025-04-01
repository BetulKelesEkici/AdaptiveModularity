import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import os
from env import BuildingMassingEnv
from datetime import datetime
import json

# Create main experiments directory
experiments_dir = "experiments"
os.makedirs(experiments_dir, exist_ok=True)

def generate_experiment_name(env_config, model_params, timesteps, reward_config=None):
    """
    Generate a descriptive name for the experiment based on key parameters.
    
    Args:
        env_config (dict): Environment configuration
        model_params (dict): Model hyperparameters
        reward_config (dict, optional): Reward function configuration
    
    Returns:
        str: Generated experiment name
    """
    # Extract key parameters
    env_params = f"{env_config['number_of_rows']}x{env_config['number_of_columns']}x{env_config['number_of_floors']}_{env_config['max_steps']}"

    # model_params_str =  "__".join([f"{k[:3]}-{v:.3f}" for k, v in model_params.items()])        
    model_params_str = f"P-{sum(model_params.values()):.20f}"

    timesteps_str = f"S-{timesteps}"

    # Add reward configuration if provided
    reward_str = ""
    if reward_config:
        reward_str = "_" + "_".join([f"{k}{v}" for k, v in reward_config.items()])
    
    # Combine all parts
    experiment_name = f"exp_{env_params}_|_{model_params_str}_|_{timesteps_str}_|_{reward_str}"
    return experiment_name

def get_next_model_number(experiment_dir):
    """Get the next available model number in the experiment directory."""
    models_dir = os.path.join(experiment_dir, "logs")
    if not os.path.exists(models_dir):
        return 1
    
    existing_models = [f for f in os.listdir(models_dir) if f.startswith("PPO_")]
    if not existing_models:
        return 1
    
    # Extract numbers from existing model names and find the maximum
    model_numbers = [int(f.split("_")[1].split(".")[0]) for f in existing_models]
    return max(model_numbers) + 1

def create_env(env_config, experiment_dir):
    """Create and wrap the environment with proper preprocessing."""
    env = BuildingMassingEnv(env_config)
    # Wrap environment with Monitor for logging
    env = Monitor(env, os.path.join(experiment_dir, "logs"))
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

    # Model hyperparameters
    model_params = {
        "learning_rate": 0.00029380954290444977,
        "n_steps": 2836,
        "batch_size": 46,
        "n_epochs": 9,
        "gamma": 0.9006421625345729,
        "gae_lambda": 0.966225693997071,
        "clip_range": 0.347,
    }

    TIMESTEPS = 25000

    # Generate experiment name and create directory
    experiment_name = generate_experiment_name(env_config, model_params, TIMESTEPS)
    experiment_dir = os.path.join(experiments_dir, experiment_name)
    
    # Create experiment directory structure
    os.makedirs(os.path.join(experiment_dir, "logs"), exist_ok=True)

    # Get next model number
    model_number = get_next_model_number(experiment_dir)
    print(f"\nStarting training for model PPO_{model_number} in experiment: {experiment_name}")

    # Create training environment
    env = create_env(env_config, experiment_dir)

    # Create evaluation environment
    eval_env = create_env(env_config, experiment_dir)

    # Create the callback for evaluation during training
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(experiment_dir, "logs", "PPO_" + str(model_number)),
        log_path=os.path.join(experiment_dir, "logs"),
        eval_freq=1000,
        deterministic=False,
        render=False
    )

    # Initialize the PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        **model_params,
        tensorboard_log=os.path.join(experiment_dir, "logs")
    )

    # Train the agent
    model.learn(
        total_timesteps=TIMESTEPS,
        callback=eval_callback,
        progress_bar=True
    )


    # Save experiment configuration
    config = {
        "env_config": env_config,
        "model_params": model_params,
        "timesteps": TIMESTEPS
    }
    with open(os.path.join(experiment_dir, "config.json"), "w") as f:
        import json
        json.dump(config, f, indent=4)

if __name__ == "__main__":
    main()
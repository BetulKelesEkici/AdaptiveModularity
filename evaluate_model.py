import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import time
from env import BuildingMassingEnv
import os
import json
from datetime import datetime

def load_experiment_config(experiment_dir):
    """Load experiment configuration from the saved config file."""
    config_path = os.path.join(experiment_dir, "config.json")
    with open(config_path, "r") as f:
        return json.load(f)

def evaluate_model(experiment_dir, num_episodes=5, render_delay=0.1):
    """
    Evaluate a trained model and visualize its performance.

    Args:
        experiment_dir (str): Path to the experiment directory containing the model and config
        num_episodes (int): Number of episodes to evaluate
        render_delay (float): Delay between steps for visualization
    """
    # Load experiment configuration
    config = load_experiment_config(experiment_dir)
    env_config = config["env_config"]

    # Create environment
    env = BuildingMassingEnv(env_config)

    # Load the trained model
    model_path = os.path.join(experiment_dir, "models", "final_model.zip")
    model = PPO.load(model_path)

    print(f"\nEvaluating experiment: {os.path.basename(experiment_dir)}")
    print("Environment configuration:", env_config)
    print("Model parameters:", config["model_params"])

    for episode in range(num_episodes):
        print(f"\nStarting Episode {episode + 1}/{num_episodes}")

        obs, _ = env.reset()
        episode_reward = 0
        done = False
        truncated = False

        while not (done or truncated):
            # Get action from model
            action, _ = model.predict(obs, deterministic=False)

            # Execute action
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

            # Render and wait
            env.render(mode="human")
            time.sleep(render_delay)

            print(f"Step reward: {reward:.2f}, Episode reward: {episode_reward:.2f}")

        print(f"Episode {episode + 1} finished with total reward: {episode_reward:.2f}")

    env.close()

if __name__ == "__main__":
    # List available experiments
    experiments_dir = "experiments"
    experiments = [d for d in os.listdir(experiments_dir) if d.startswith("exp_")]
    
    if not experiments:
        print("No experiments found in the experiments directory.")
        exit(1)
    
    print("Available experiments:")
    for i, exp in enumerate(experiments):
        print(f"{i+1}. {exp}")
    
    # Let user choose which experiment to evaluate
    while True:
        try:
            choice = int(input("\nEnter the number of the experiment to evaluate (or 0 to exit): "))
            if choice == 0:
                exit(0)
            if 1 <= choice <= len(experiments):
                break
            print("Invalid choice. Please try again.")
        except ValueError:
            print("Please enter a valid number.")
    
    experiment_dir = os.path.join(experiments_dir, experiments[choice-1])
    
    # Get evaluation parameters
    try:
        num_episodes = int(input("Enter number of episodes to evaluate (default: 5): ") or "5")
        render_delay = float(input("Enter render delay in seconds (default: 0.1): ") or "0.1")
    except ValueError:
        print("Using default values due to invalid input.")
        num_episodes = 5
        render_delay = 0.1
    
    # Run evaluation
    evaluate_model(
        experiment_dir=experiment_dir,
        num_episodes=num_episodes,
        render_delay=render_delay
    )
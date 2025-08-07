from stable_baselines3 import PPO
import time
from env import BuildingMassingEnv
import os
import json

def load_experiment_config(experiment_dir):
    """Load experiment configuration from the saved config file."""
    config_path = os.path.join(experiment_dir, "config.json")
    with open(config_path, "r") as f:
        return json.load(f)

def list_available_models(experiment_dir):
    """List all available models in the experiment directory."""
    logs_dir = os.path.join(experiment_dir, "logs")
    if not os.path.exists(logs_dir):
        return []

    models = [f for f in os.listdir(logs_dir) if f.startswith("PPO_")]
    return sorted(models, key=lambda x: int(x.split("_")[1].split(".")[0]))

def evaluate_model(experiment_dir, model_name, num_episodes=5, render_delay=0.1):
    """
    Evaluate a trained model and visualize its performance.

    Args:
        experiment_dir (str): Path to the experiment directory containing the model and config
        model_name (str): Name of the model to evaluate (e.g., "PPO_1")
        num_episodes (int): Number of episodes to evaluate
        render_delay (float): Delay between steps for visualization
    """
    # Load experiment configuration
    # config = load_experiment_config(experiment_dir)
    # env_config = config["env_config"]

    env_config = {
        "number_of_floors": 1,
        "number_of_rows": 20,
        "number_of_columns": 20,
        "max_steps": 400
    }

    # Create environment
    env = BuildingMassingEnv(env_config)

    # Load the trained model
    model_path = os.path.join(experiment_dir, "logs", model_name, "best_model.zip")
    model = PPO.load(model_path)

    print(f"\nEvaluating experiment: {os.path.basename(experiment_dir)}")
    print(f"Model: {model_name}")
    print("Environment configuration:", env_config)
    # print("Model parameters:", config["model_params"])

    for episode in range(num_episodes):
        print(f"\nStarting Episode {episode + 1}/{num_episodes}")

        obs, _ = env.reset()
        episode_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            # Get action from model
            action, _ = model.predict(obs, deterministic=False)

            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)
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

    # List available models in the experiment
    available_models = list_available_models(experiment_dir)
    if not available_models:
        print("No models found in this experiment.")
        exit(1)

    print("\nAvailable models:")
    for i, model in enumerate(available_models):
        print(f"{i+1}. {model}")

    # Let user choose which model to evaluate
    while True:
        try:
            model_choice = int(input("\nEnter the number of the model to evaluate (or 0 to exit): "))
            if model_choice == 0:
                exit(0)
            if 1 <= model_choice <= len(available_models):
                break
            print("Invalid choice. Please try again.")
        except ValueError:
            print("Please enter a valid number.")

    model_name = available_models[model_choice-1]

    # Get evaluation parameters
    try:
        num_episodes = int(input("Enter number of episodes to evaluate (default: 5): ") or "5")
        render_delay = float(input("Enter render delay in seconds (default: 0.1): ") or "0.1")
    except ValueError:
        print("Using default values due to invalid input.")
        num_episodes = 5
        render_delay = 0.001

    # Run evaluation
    evaluate_model(
        experiment_dir=experiment_dir,
        model_name=model_name,
        num_episodes=num_episodes,
        render_delay=render_delay
    )
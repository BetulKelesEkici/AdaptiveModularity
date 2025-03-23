import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import time
from env import BuildingMassingEnv

def evaluate_model(model_path, env_config, num_episodes=5, render_delay=0.1):
    """
    Evaluate a trained model and visualize its performance.

    Args:
        model_path (str): Path to the saved model
        env_config (dict): Environment configuration
        num_episodes (int): Number of episodes to evaluate
        render_delay (float): Delay between steps for visualization
    """
    # Create environment
    env = BuildingMassingEnv(env_config)

    # Load the trained model
    model = PPO.load(model_path)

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
    # Environment configuration (same as training)
    env_config = {
        "number_of_floors": 1,
        "number_of_rows": 20,
        "number_of_columns": 20,
        "max_steps": 1000
    }

    # Evaluate the best model
    evaluate_model(
        # model_path="models/best_model/best_model.zip",
        model_path="models/final_model.zip",
        env_config=env_config,
        num_episodes=5,
        render_delay=0.05
    )
import numpy as np
import time
from env import BuildingMassingEnv

def test_random_actions(num_episodes=5, steps_per_episode=100, render_delay=0.1):
    """
    Test the BuildingMassingEnv with random actions and visualization.

    Args:
        num_episodes (int): Number of episodes to run
        steps_per_episode (int): Maximum steps per episode
        render_delay (float): Delay between steps for visualization (in seconds)
    """
    # Environment configuration
    env_config = {
        "number_of_floors": 5,
        "number_of_rows": 8,
        "number_of_columns": 8,
        "max_steps": steps_per_episode
    }

    # Create environment
    env = BuildingMassingEnv(env_config)

    for episode in range(num_episodes):
        print(f"\nStarting Episode {episode + 1}/{num_episodes}")

        # Reset environment
        observation, _ = env.reset()
        episode_reward = 0

        # Run one episode
        for step in range(steps_per_episode):
            # Generate random action
            action = env.action_space.sample()

            # Take step in environment
            observation, reward, done, truncated, info = env.step(action)
            episode_reward += reward

            # Render the current state
            env.render(mode="human")
            time.sleep(render_delay)  # Add delay for visualization

            # Print step information
            print(f"Step {step + 1}: Reward = {reward:.2f}, Cumulative Reward = {episode_reward:.2f}")

            if done or truncated:
                print(f"Episode finished after {step + 1} steps")
                break

        print(f"Episode {episode + 1} finished with total reward: {episode_reward:.2f}")

    # Clean up
    env.close()

if __name__ == "__main__":
    # Run test with random actions
    test_random_actions(
        num_episodes=3,      # Number of episodes to run
        steps_per_episode=500, # Steps per episode
        render_delay=0.1     # Delay between steps (seconds)
    )
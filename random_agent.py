import numpy as np
from env import BuildingMassingEnv
import time

# Configuration for the environment
env_config = {
    "number_of_floors": 1,
    "number_of_rows": 20,
    "number_of_columns": 20,
    "max_steps": 400
}

# Create the environment
env = BuildingMassingEnv(env_config)

# Number of episodes to run
num_episodes = 5

for episode in range(num_episodes):
    print(f"\nStarting Episode {episode + 1}")

    # Reset the environment
    observation, _ = env.reset()
    episode_reward = 0
    done = False
    truncated = False

    while not (done or truncated):
        # Generate random action
        action = env.action_space.sample()

        # Take a step in the environment
        observation, reward, done, truncated, info = env.step(action)
        episode_reward += reward

        # Render the current state
        env.render(mode="human")
        time.sleep(0.05)  # Add a small delay to make visualization easier to follow

        print(f"Step reward: {reward:.2f} | Episode reward: {episode_reward:.2f}")

    print(f"Episode {episode + 1} finished with total reward: {episode_reward:.2f}")

# Close the environment
env.close()
print("\nRandom agent simulation completed!")
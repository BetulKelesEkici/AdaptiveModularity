from env import BuildingMassingEnv
import time

# Configuration for the environment
env_config = {
    "NUM_OF_FLOORS": 1,
    "NUM_OF_ROWS": 8,
    "NUM_OF_COLUMNS": 8,
    "MAX_STEPS": 1500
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
    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Generate random action
        action = env.action_space.sample()

        print(f"Action taken: {action}")

        # Take a step in the environment
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"Episode ended! Terminated: {terminated}, Truncated: {truncated}")
            input("Press Enter to continue...")
            break
        episode_reward += reward

        # Render the current state
        env.render(mode="human")
        time.sleep(0.0001)  # Add a small delay to make visualization easier to follow

        print(f"Step reward: {reward:.2f} | Episode reward: {episode_reward:.2f}")

    print(f"Episode {episode + 1} finished with total reward: {episode_reward:.2f}")

# Close the environment
env.close()
print("\nRandom agent simulation completed!")
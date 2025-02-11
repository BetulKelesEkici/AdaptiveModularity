import os
import cv2
import random
import string
import datetime
import numpy as np
import gymnasium as gym
from tqdm import tqdm
import time

from env import (
    CellularMassingEnv,
)


def generate_run_id(length=8):
    # Generate a random string of letters and digits
    random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=length))
    # Get the current timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # Combine the timestamp with the random string
    random_id = f"{timestamp}_{random_string}"

    return random_id

def check_env(
        environ: gym.Env,
        log_dir: str, 
        num_iterations: int = 10, 
        render: bool = False,
        render_mode: str = "human",
    ):
    """
    Function to test a gym environment.

    Parameters:
    - environ: The gym environment to be tested.
    - num_iterations: The number of steps to be tested.
    - render: A boolean indicating whether to render each step.
    """

    # Get the action space from the environment
    action_space = environ.action_space
    print(f"Action Space: {action_space}")

    # Get the action space from the environment
    observation_space = environ.observation_space
    print(f"Observation Space: {observation_space}")

    # Reset the environment before starting
    init_observation, _ = environ.reset()
    # print(f"Initial Observation: {init_observation}")
    # print(init_observation.dtype)
    # prev_obs = init_observation.copy()

    cumul_reward = 0.0

    for i in range(num_iterations):
        # Sample a random action
        action = action_space.sample()

        # start_time = time.time()
        # Execute the action
        observation, reward, done, truncated, info = environ.step(action)
        # end_time = time.time()

        # Calculate elapsed time
        # elapsed_time = end_time - start_time
        # print("Elapsed Step Time:", elapsed_time, "seconds")

        # Print debug information
        print(f"Iteration {i+1}")
        print(f"Action taken: {action}")

        # if np.allclose(prev_obs, observation, atol=1e-8):
        #     print("Observation is the same!")

        # print(f"Observation: {observation}")
        # print(observation.dtype)

        print(f"Reward: {reward}")
        # cumul_reward += reward

        # print(f"Done: {done}")
        # print(f"Info: {info}")
        # prev_obs = observation.copy()

        # Render episode step if required
        if render:
            frame = environ.render(mode=render_mode)

            if render_mode == "rgb_array":
                cv2.imwrite(f"{log_dir}{environ.eps}-{environ.stp}.png", frame)

        # Break the loop if the episode has ended
        # if done or truncated:
        #     print("Episode finished after {} timesteps".format(i+1))
        #     print(f"Episode Reward: {cumul_reward}")
        #     break

    # Close the environment rendering
    environ.close()

if __name__ == '__main__':
    env_config = {  
        "name": "cellular-massing-env-v0",
        "directory": './',
        "number_of_floors": 10,
        "number_of_columns": 10,
        "number_of_rows": 10,
        "max_steps": 200,  # max steps per episode
        "version": 'mlp', 
    }
    environ = CellularMassingEnv(env_config)
    
    render = True
    render_mode = "human"  # "human" or "rgb_array"
    
    # Environment config
    run_id = generate_run_id()
    log_dir = f"./logs/renders/check-{run_id}/"
    # Make dir if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    check_env(
        environ, 
        log_dir,
        1000, 
        render, 
        render_mode,
    )

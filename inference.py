import os
import cv2
import random
import string
import datetime
import time

import numpy as np
import ray
from ray import tune
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.policy.policy import Policy
from ray.rllib.models.catalog import ModelCatalog
from nets import (
    MLPActorModel, MLPQModel,
    GCNActorModel, GCNQModel,
    GCNPolicyModel,
    GATActorModel, GATQModel,
    GATPolicyModel,
    FeaStPolicyModel,
)
from action_dist import BetaDist
from scipy.stats import beta
from ray.tune.registry import register_env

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

# Environment config
run_id = generate_run_id()
log_dir = f"./logs/renders/inference-{run_id}/"  # Replace with your own dir
# Make dir if it doesn't exist
os.makedirs(log_dir, exist_ok=True)

env_name = "cellular-massing-env-v0"
env_config = {
    "name": env_name,
    "directory": log_dir,
    "number_of_floors": 10,
    "number_of_columns": 10,
    "number_of_rows": 10,
    "max_steps": 1000,  # max steps per episode
    "version": 'mlp',
    "use_her": False,
}
tune.register_env(env_name, lambda config: CellularMassingEnv(config))

# Initialize Ray
ray.init(ignore_reinit_error=True)

# register custom models
ModelCatalog.register_custom_model("actor_mlp_net", MLPActorModel)
ModelCatalog.register_custom_model("q_mlp_net", MLPQModel)
ModelCatalog.register_custom_model("actor_gcn_net", GCNActorModel)
ModelCatalog.register_custom_model("q_gcn_net", GCNQModel)
ModelCatalog.register_custom_model("actor_gat_net", GATActorModel)
ModelCatalog.register_custom_model("q_gat_net", GATQModel)
ModelCatalog.register_custom_model("gcn_policy_net", GCNPolicyModel)
ModelCatalog.register_custom_model("gat_policy_net", GATPolicyModel)
ModelCatalog.register_custom_model("feast_policy_net", FeaStPolicyModel)
ModelCatalog.register_custom_model("feast_policy_0", FeaStPolicyModel)
ModelCatalog.register_custom_model("feast_policy_1", FeaStPolicyModel)
# register custom distribution
ModelCatalog.register_custom_action_dist("beta_dist", BetaDist)

C = "20"

# Path to the checkpoint (replace with your checkpoint path)
checkpoint_path = "/Users/mansurmuazekici/ray_results/ppo_beta_mlp_01/PPO_CellularMassingEnv_cbde0_00000_0_2024-11-23_12-24-53/checkpoint_0000" + str(C) + "/"
policy_path = "/Users/mansurmuazekici/ray_results/ppo_beta_mlp_01/PPO_CellularMassingEnv_cbde0_00000_0_2024-11-23_12-24-53/checkpoint_0000" + str(C) + "/policies/default_policy"
# Restore the trained model
# algo = Algorithm.from_checkpoint(checkpoint_path)
policy = Policy.from_checkpoint(policy_path)

# Inference
env = CellularMassingEnv(env_config)

render_mode = "rgb_array"  # "human" or "rgb_array"

num_episodes = 1
for _ in range(num_episodes):
    episode_reward = 0
    done = False
    truncated = False
    obs, _ = env.reset()
    # print()
    # print(obs)
    # print()
    # print(obs['nodes'].shape)
    # start_time = time.time()

    x = 0

    while not (done or truncated):
        x += 1
        action, _, model_out = policy.compute_single_action(
            obs=obs,
            explore=True,
        )

        # print(len(action))
        print(action)  # debug

        # Convert actions to beta distribution outputs
        beta_actions = []
        for a in action:
            # Clip action to [0,1] range since beta distribution is defined on this interval
            a = np.clip(a, -1, 1)
            # Use scipy.stats beta distribution with parameters derived from the action
            # Using alpha=a*10+1 and beta=(1-a)*10+1 to get a peaked distribution around the action value
            # beta_dist = beta.rvs(a*10+1, (1-a)*10+1, size=1)[0]
            beta_actions.append(a)

        # print(len(beta_actions))
        print(beta_actions)  # debug

        obs, reward, done, truncated, _ = env.step(beta_actions)

        # log renders
        frame = env.render(mode=render_mode)

        if render_mode == "rgb_array" and x % 100 == 0:
            cv2.imwrite(f"{log_dir}finalForPaper_C{str(C)}-{env.stp}.png", frame)
            # print(f"Saved render {log_dir}-4ea92-{env.stp}.png")

        # episode_reward += reward

    # end_time = time.time()

    # Calculate elapsed time
    # elapsed_time = end_time - start_time
    # print("Elapsed Step Time:", elapsed_time, "seconds")

    # print(f"Episode reward: {episode_reward}")

# Close the environment and shutdown Ray
env.close()
ray.shutdown()
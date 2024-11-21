from building import Building
from cell import (
    EMPTY_TYPE,
    CORE_TYPE,
    CORRIDOR_TYPE,
    BUILTUP_TYPE,
    CELL_TYPES,
    ACTION_SPACE_CELL_TYPES,
)
import random

import numpy as np
from typing import Optional, Union, Any
from collections import OrderedDict
import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces import Box, Dict, Tuple
from gymnasium.envs.registration import EnvSpec
from ray.rllib.env.env_context import EnvContext
from env_utils import plt2arr, remap

from matplotlib import use
import matplotlib.pyplot as plt

use("Agg")
from matplotlib.patches import Patch, Polygon
import cv2
import math
import random
from operator import itemgetter


class CellularMassingEnv(gym.Env):
    def __init__(self, env_config: EnvContext):
        super(CellularMassingEnv, self).__init__()

        # Configuration dictionary containing environment parameters
        self.env_name = env_config["name"]
        self.version = env_config["version"]
        self.dir = env_config["directory"]
        self.number_of_columns = env_config["number_of_columns"]
        self.number_of_rows = env_config["number_of_rows"]
        self.number_of_floors = env_config["number_of_floors"]

        self.spec = gym.envs.registration.EnvSpec(env_config["name"])
        self.spec.max_episode_steps = env_config["max_steps"]
        self.max_steps = env_config["max_steps"]

        self.max_nodes = 200  # nodes and edges for, do we need limitations and according to what we should define?
        self.max_edges = 200
        self.gamma = 0.99  # discount factor for rewards

        self.min_action, self.max_action = -1.0, 1.0
        self.min_obs, self.max_obs = 0.0, 1.0

        self.action_dim = 4
        self.action_space = Box(
            low=self.min_action,
            high=self.max_action,
            shape=(self.action_dim,),
            dtype=np.float32,
        )
        self.b = Building(
            self.number_of_floors, self.number_of_columns, self.number_of_rows
        )  # fix initial building part

        self.encoded_types = np.linspace(
            self.min_obs, 
            self.max_obs, 
            len(CELL_TYPES)
        ).tolist()

        if (
            self.version == "mlp"
        ):  # Multi Layer Perceptron (ann)-a flat observation space
            self.obs_dim = (
                self.b.number_of_columns
                * self.b.number_of_rows
                * self.b.number_of_floors
                * 4  # 4 values per cell
            )
            self.observation_space = Box(
                low=self.min_obs,
                high=self.max_obs,
                shape=(self.obs_dim,),
                dtype=np.float32,
            )

        elif (
            self.version == "gnn"
        ):  # Graph Neural Network-graph-based observation space
            self.node_dim = 3  # These values ​​must be variable?
            self.edge_dim = 44
            self.observation_space = Box(
                low=self.min_obs,
                high=self.max_edges,
                shape=(3 * self.max_nodes, self.edge_dim),
                dtype=np.float32,
            )
        else:
            raise ValueError(
                f"{self.version} is not supported as a version. Choose either mlp or gnn."
            )

        self.screen = None
        self.isopen = True
        self.stp = 0
        self.eps = 0
        self.performance = 0.0
        self.prev_performance = 0.0
        self.rwd = 0.0
        self.cumul_rwd = 0.0

    def reset(self, *, seed=None, options=None):
        self.eps += 1  # increment episode counter
        self.stp = 0  # reset step counter
        self.rwd = 0.0
        self.cumul_rwd = 0.0  # reset cumulative reward

        # Reset building state to initial state
        self.b.reset_building()
        # get initial performance evaluation
        # hierarchically we will go floor by floor
        self.performance, _ = self.b.evaluate_building(0)  # todo: add floor ıdx
        self.prev_performance = self.performance

        if self.version == "mlp":
            init_state = self.get_observation()
            return init_state.astype(np.float32), {}
        elif self.version == "gnn":
            init_state = self.get_observation()
            return init_state, {}
        else:
            raise ValueError(
                f"{self.version} is not supported as a version. Choose either mlp or gnn."
            )

    def step(self, action):
        self.stp += 1
        self.current_action = action
        floor_idx = action[0]
        row_idx = action[1]
        column_idx = action[2]
        cell_type = action[3]

        # Action decoding
        floor_idx = round(
            remap(
                floor_idx,
                self.min_action,
                self.max_action,
                0,
                self.b.number_of_floors - 1,
            )
        )
        row_idx = round(
            remap(
                row_idx,
                self.min_action,
                self.max_action,
                0,
                self.b.number_of_rows - 1,
            )
        )
        column_idx = round(
            remap(
                column_idx,
                self.min_action,
                self.max_action,
                0,
                self.b.number_of_columns - 1,
            )
        )
        cell_type_id = round(
            remap(
                cell_type,
                self.min_action,
                self.max_action,
                0,
                len(ACTION_SPACE_CELL_TYPES) - 1,
            )
        )
        cell_type = ACTION_SPACE_CELL_TYPES[cell_type_id]

        # print(f"\nAttempting action:")
        # print(f"Floor: {floor_idx}, Row: {row_idx}, Column: {column_idx}, Type: {cell_type}")
        
        # perform action
        self.b.perform_action(floor_idx, row_idx, column_idx, cell_type)
        
        # terminate episode when max steps is reached
        truncated = self.stp >= self.max_steps

        # get current observation
        if self.version == "mlp":
            self.performance, done = self.b.evaluate_building(floor_idx)
            state = self.get_observation()  # get current observation
            self.rwd = self.gamma * self.performance - self.prev_performance

        elif self.version == "gnn":
            self.performance, done = self.b.evaluate_building(floor_idx)
            state = self.get_observation()
            self.rwd = self.gamma * self.performance - self.prev_performance
            self.rwd = self.gamma * self.performance - self.prev_performance
            # if the function works same whay we are dividing according to model version? will the funtions differ?

        else:
            raise ValueError(
                f"{self.version} is not supported as a version. Choose either mlp or gnn."
            )

        # update cummulative reward
        self.cumul_rwd += self.rwd
        # update previous performance value with current one
        self.prev_performance = self.performance 
        # how performance function works and diff from reward?

        # print(f"eps {self.eps}, stp {self.stp}, score {self.performance}, rwd {self.rwd}, cumulRwd {self.cumul_rwd}")  # debug
        # self.b.print_floor_state(floor_idx)

        if self.version == "mlp":
            return state.astype(np.float32), self.rwd, done, truncated, {}
        elif self.version == "gnn":
            return state, self.rwd, done, truncated, {}
        else:
            raise ValueError(
                f"{self.version} is not supported as a version. Choose either mlp or gnn."
            )

    def get_observation(self):
        if self.version != "mlp":
            raise ValueError("This observation function is only for MLP version")
        
        # Initialize observation array with zeros
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        
        # Flatten the 3D building state into 1D array
        idx = 0
        for floor_idx in range(self.b.number_of_floors):
            for row_idx in range(self.b.number_of_rows):
                for col_idx in range(self.b.number_of_columns):
                    cell = self.b.building_state[floor_idx][row_idx][col_idx]
                    
                    # Encode cell type
                    if cell.type == EMPTY_TYPE:
                        cell_type_encoding = self.encoded_types[0]
                    elif cell.type == BUILTUP_TYPE:
                        cell_type_encoding = self.encoded_types[1]
                    elif cell.type == CORRIDOR_TYPE:
                        cell_type_encoding = self.encoded_types[2]
                    elif cell.type == CORE_TYPE:
                        cell_type_encoding = self.encoded_types[3]
                    
                    # Add availability information
                    if cell.is_available_for_builtups:
                        builtup_avail = 1.0
                    else:
                        builtup_avail = 0.0
                        
                    if cell.is_available_for_corridors:
                        corridor_avail = 1.0
                    else:
                        corridor_avail = 0.0
                    
                    # Normalize unit ID if present
                    if cell.unit_id is not None:
                        unit_id = float(cell.unit_id) / max(1, len(self.b.housing_units))
                    else:
                        unit_id = 0.0
                    
                    # Pack the cell information into the observation
                    obs[idx] = cell_type_encoding
                    obs[idx + 1] = builtup_avail
                    obs[idx + 2] = corridor_avail
                    obs[idx + 3] = unit_id
                    
                    idx += 4
        
        return obs

    def render(self, mode="rgb_array"):
        assert mode in [
            "human",
            "rgb_array",
        ], "Invalid mode, must be either 'human' or 'rgb_array'"

        frame = self.make_screen()
        bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        if mode == "human":
            cv2.imshow("RL building massing", bgr_array)
            cv2.waitKey(0)
            pass

        return bgr_array if mode == "rgb_array" else self.isopen

    def make_screen(self):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create arrays for voxel positions and colors
        voxels = np.zeros((self.number_of_rows, self.number_of_columns, self.number_of_floors), dtype=bool)
        colors = np.empty(voxels.shape + (4,))  # RGBA colors
        
        # Define a list of colors for different units
        unit_colors = [
            (0.8, 0.2, 0.2),  # red
            (0.2, 0.8, 0.2),  # green
            (0.2, 0.2, 0.8),  # blue
            (0.8, 0.8, 0.2),  # yellow
            (0.8, 0.2, 0.8),  # magenta
            (0.2, 0.8, 0.8),  # cyan
        ]
        
        # Fill the voxel and color arrays based on building state
        for floor_idx in range(self.number_of_floors):
            for row_idx in range(self.number_of_rows):
                for col_idx in range(self.number_of_columns):
                    cell = self.b.building_state[floor_idx][row_idx][col_idx]
                    
                    # Set voxel to True if cell is not empty
                    if cell.type != EMPTY_TYPE:
                        voxels[row_idx, col_idx, floor_idx] = True
                        
                        if cell.type == BUILTUP_TYPE:
                            if cell.unit_id is not None:
                                # Use unit_id to determine color from unit_colors
                                color_index = cell.unit_id % len(unit_colors)
                                colors[row_idx, col_idx, floor_idx] = (*unit_colors[color_index], 1.0)
                            else:
                                colors[row_idx, col_idx, floor_idx] = (0.8, 0.8, 0.8, 1.0)  # Gray
                        elif cell.type == CORE_TYPE:
                            colors[row_idx, col_idx, floor_idx] = (0.94, 0.64, 0.11, 1.0)  # Orange
                        elif cell.type == CORRIDOR_TYPE:
                            colors[row_idx, col_idx, floor_idx] = (0.7, 0.78, 0.76, 1.0)  # Light gray
        
        # Plot voxels
        ax.voxels(voxels, facecolors=colors, edgecolor='k', alpha=0.9)

        ax.set_xlim(0, self.number_of_rows)
        ax.set_ylim(0, self.number_of_columns) 
        ax.set_zlim(0, self.number_of_floors)

        # Set labels and title
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        reward = float("{0:.2f}".format(self.rwd))
        cum_reward = float("{0:.2f}".format(self.cumul_rwd))
        
        title_str = f"Ep {self.eps} | Stp {self.stp} | Rwd {reward} | Cum_Rwd {cum_reward}"
        plt.title(title_str, fontsize=14, fontweight="bold")
        
        # Set the view angle
        ax.view_init(elev=30, azim=45)
        
        # Adjust the plot layout
        plt.tight_layout()
        
        # Convert plot to numpy array
        frame = plt2arr(fig)
        plt.close(fig)
        
        return frame

    def close(self):
        self.isopen = False


# env_config = {
#     "name": "CellularMassing-v0",
#     "version": "mlp",
#     "directory": "/path/to/env/files",
#     "max_steps": 200,
#     "number_of_floors": 10,
#     "number_of_columns": 10,
#     "number_of_rows": 10,
# }

# myEnv = CellularMassingEnv(env_config)

# # Reset environment to start new episode
# obs, _ = myEnv.reset()

# # Make 500 random steps with dummy actions
# for _ in range(500):
#     # Generate random action values between -1 and 1
#     action = np.random.uniform(myEnv.min_action, myEnv.max_action, size=4)
    
#     # Take step in environment
#     obs, reward, done, truncated, info = myEnv.step(action)
    
#     print(f"Action: {action}")
#     print(f"Reward: {reward}")
#     print(f"Observation shape: {obs.shape}")
#     print(f"Observation: {obs}")

#     frame = myEnv.render(mode="human")
    
#     if done:
#         break
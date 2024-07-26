import numpy as np 
from typing import Optional, Union, Any
from collections import OrderedDict
import gymnasium as gym 
from gymnasium import spaces
from gymnasium.spaces import Box, Dict, Tuple
from gymnasium.envs.registration import EnvSpec
from ray.rllib.env.env_context import EnvContext
from env_utils import plt2arr, generate_unique_id, remap

from matplotlib import use
import matplotlib.pyplot as plt 
use("Agg")
from matplotlib.patches import Patch, Polygon 
import cv2
import math


class CellularMassingEnv(gym.Env): # is this a registered environment or newly creating? 
    # To get the environment specifications for a registered environment, use gymnasium.spec() so which registered environment we are using?
    #ok ı got the answer we are making our own custom environment
    # are we going to connect multiple tuple of simple spaces for each floor? each floor made by grid custom spaces?
    spec = EnvSpec("cellular-massing-env-v0", "no-entry-point")
    state: np.ndarray
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 10}
    #initialize the environment (environment's paramater and spaces)
    #HH: add housing unit id to built up and courtyard cells 
    def __init__(self, env_config: EnvContext):
        super(CellularMassingEnv, self).__init__()
        #Configuration dictionary containing environment parameters
        self.env_name = env_config['name']
        self.version = env_config['version']
        self.dir = env_config['directory']

        self.spec = gym.envs.registration.EnvSpec(env_config['name'])
        self.spec.max_episode_steps = env_config['max_steps']

        self.max_steps = env_config['max_steps']
        self.n_floors = env_config['n_floors']
        self.n_cells_length = env_config['n_cells_length'] #(? x and y means grid size for a floor?) ok it means how many cells will be placed in a direction?
        self.n_cells_width = env_config['n_cells_width']
        self.cell_length = 3
        self.cell_width = 3
        self.cell_height = 3
        self.cell_ids = set()
        self.max_nodes = 200 #nodes and edges for, do we need limitations and according to what we should define?
        self.max_edges = 200
        self.gamma = 0.99 # discount factor for rewards

        self.min_action, self.max_action = -1.0, 1.0
        self.min_obs, self.max_obs = 0.0, 1.0

        self.init_building_state = self.make_init_building_state()

        self.state_colors = {
            "builtup": "#F95D5D",
            "courtyard": "#7FC78D",
            "empty": "#E6E9E9",
            "core": "#F0A21B"
        }

        self.types_list = ["builtup", "courtyard", "empty", "core"]
        self.encoded_types = np.linspace(self.min_obs, self.max_obs, len(self.types_list)).tolist()
        self.orientations_list = ["N", "E", "S", "W"]

        # Define the action space 
        self.action_dim = 5 # what are the different 3 actions?
        #which cells 3 alread (floor, row, column)
        #type
        #orientation
        #housing unit id

        self.action_space = Box(low=self.min_action, high=self.max_action, shape=(self.action_dim,), dtype=np.float32)
        #action spaces are 3d cellular array? 1d flat vector 

        if self.version == "mlp": # Multi Layer Perceptron (ann)-a flat observation space
            self.obs_dim = self.n_cells_length * self.n_cells_width * self.n_floors
            self.observation_space = Box(
                low=self.min_obs, high=self.max_obs,
                shape=(self.obs_dim,), 
                dtype=np.float32,
            )

        elif self.version == "gnn": #Graph Neural Network-graph-based observation space
            self.node_dim = 3 #These values ​​must be variable?
            self.edge_dim = 44
            self.observation_space = Box(
                low=self.min_obs, high=self.max_edges,
                shape=(3*self.max_nodes, self.edge_dim), 
                dtype=np.float32
            )
        else:
            raise ValueError(f"{self.version} is not supported as a version. Choose either mlp or gnn.")

        self.screen = None
        self.isopen = True

        # self.prev_state = None
        self.stp = 0
        self.eps = 0
        self.performance = 0.0
        self.prev_performance = 0.0
        self.rwd = 0.0
        self.cumul_rwd = 0.0

        # self.reset()

    def reset(self, *, seed=None, options=None):
        self.eps += 1  # increment episode counter 
        self.stp = 0  # reset step counter 
        self.rwd = 0.0
        self.cumul_rwd = 0.0  # reset cumulative reward

        # Reset building state to initial state
        self.cell_ids = set()
        self.building_state = self.init_building_state.copy()

        # get initial performance evaluation
        # hierarchically we will go floor by floor
        self.performance = self.evaluate_building()
        self.prev_performance = self.performance

        if self.version == "mlp":
            init_state = self.get_observation()
            return init_state.astype(np.float32), {}
        elif self.version == "gnn":
            init_state = self.get_observation()
            return init_state, {}
        else:
            raise ValueError(f"{self.version} is not supported as a version. Choose either mlp or gnn.")

    def step(self, action):
        self.stp += 1  

        # get action
        # action = [column_idx, row_idx, floor_idx, cell_type, orientation]
        # self.current_action = action
        # HH: reverse action encoding to modify building state object
        column_idx = action[0]
        row_idx = action[1]
        floor_idx = action[2]
        cell_type = action[3]
        orientation = action[4]
        housing_unit_id = action[5]

        # Action decoding
        room_type_id = round(remap(cell_type.item(), self.min_action, self.max_action, 0, len(self.types_list) - 1))  # type id to assign (what type of the cell action sign)
        room_type_name = self.types_list[room_type_id]

        orientation_id = round(remap(orientation.item(), self.min_action, self.max_action, 0, len(self.orientations_list) - 1))  # orientation id to assign (-1.0 to 1.0 remap this to 0 - 3 which has equivalent in the orientation array)
        orientation_name = self.orientations_list[orientation_id]

        # perform action
        # HH: add building state modification code here
        self.building_state[floor_idx][row_idx][column_idx]["type"] = room_type_name
        self.building_state[floor_idx][row_idx][column_idx]["orientation"] = orientation_name
        #evaluation and terminal conditions via objects

        # terminate episode when max steps is reached
        truncated = self.stp >= self.max_steps
        #termination option needs to defined? reward of 0 no minus
        #truncated, not 0 value state, only episode limit

        # get current observation 
        if self.version == 'mlp':
            self.performance = self.evaluate_building()
            done = self.check_terminal_conditions()
            state = self.get_observation()  # get current observation
            self.rwd = self.gamma*self.performance - self.prev_performance

        elif self.version == "gnn":
            self.performance = self.evaluate_building()
            done = self.check_terminal_conditions()
            state = self.get_observation()
            self.rwd = self.gamma*self.performance - self.prev_performance
            #if the function works same whay we are dividing according to model version? will the funtions differ?

        else:
            raise ValueError(f"{self.version} is not supported as a version. Choose either mlp or gnn.")
        
        # update cummulative reward
        self.cumul_rwd += self.rwd
        # update previous performance value with current one
        self.self.prev_performance = self.performance
        # how performance function works and diff from reward?

        # print(f"eps {self.eps}, stp {self.stp}, score {self.performance}, rwd {self.rwd}, cumulRwd {self.cumul_rwd}")  # debug

        if self.version == "mlp":
            return state.astype(np.float32), self.rwd, done, truncated, {}
        elif self.version == "gnn":
            return state, self.rwd, done, truncated, {}
        else:
            raise ValueError(f"{self.version} is not supported as a version. Choose either mlp or gnn.")
    
    def get_horizontal_neighbors(self, cell, building):
        horizontal_neighbors = []
        floor_idx, row_idx, column_idx = cell["floor_idx"], cell["row_idx"], cell["column_idx"]
        directions = [
            (0, 0, 1),  # Right
            (0, 1, 0),  # Up
            (0, 0, -1), # Left
            (0, -1, 0)  # Down
        ]

        for d in directions:
            n_floor, n_row, n_col = floor_idx, row_idx + d[1], column_idx + d[2]
            if 0 <= n_floor < len(building) and 0 <= n_row < len(building[0]) and 0 <= n_col < len(building[0][0]):
                horizontal_neighbors.append(building[n_floor][n_row][n_col])

        return horizontal_neighbors

    def get_vertical_neighbors(self, cell, building):
        vertical_neighbors = []
        floor_idx, row_idx, column_idx = cell["floor_idx"], cell["row_idx"], cell["column_idx"]
        directions = [
            (1, 0, 0),  # Above
            (-1, 0, 0)  # Below
        ]

        for d in directions:
            n_floor, n_row, n_col = floor_idx + d[0], row_idx, column_idx
            if 0 <= n_floor < len(building) and 0 <= n_row < len(building[0]) and 0 <= n_col < len(building[0][0]):
                vertical_neighbors.append(building[n_floor][n_row][n_col])

        return vertical_neighbors

    def evaluate_building(self, building):
        raise NotImplementedError
        score = 0
        for floor in self.building_state:
            for row in floor:
                for cell in row:
                    if cell["type"] == "builtup":
                        horizontal_neighbors = self.get_horizontal_neighbors(cell["column_idx"], cell["row_idx"], cell["floor_idx"])
                        if all(neighbor["type"] in ["empty", "courtyard"] for neighbor in horizontal_neighbors):
                            score += 1
                        else:
                            score -= 1
                    # Additional conditions and scoring rules can be added here
        return score
    #design constraints, structural integrity...
    #if in a floor x the housing units are not consist of 2-10 cells
    #if any housing unit in floor x does not have courtyard belongs to them
    #if any housing unit does not have access to vertical core
    #if any courtyard does not access to the outside
    #if any built up cells placed at the top of a empty or courtyard cells 
    #if any built up cells belongs to a housng unit does not have adjacentness to other built up cells 
     
    def check_terminal_conditions(self, building):
        raise NotImplementedError
    #evaluation of the building is not satisfying
        if evaluate_building(self,building):
            terminated = True
    # what we will differ form the evaluate building function
    #if we will go hierarchically, if any housing unit in the completed floors does not private courtyard 
    #if we will go hierarchically, if any housing unit in the completed floors does not has access to vertical core
    #if we will go hierarchically, if any housing unit in the completed floors are not consist of 2-10 cells

    def get_observation(self, building):
        raise NotImplementedError
    # 2 different format for mlp and gnn?

    def make_init_building_state(self):
        init_building_state = [[[{
            "id": generate_unique_id(length=7, existing_ids=self.cell_ids),
            "type": "empty", # "empty" initially
            "orientation": "N", # default orientation is set to north
            "column_idx": i, # coords on the floor plate grid
            "row_idx": j,
            "floor_idx": k, # floor index
            "unit_id": None, # no unit id initially
            # "neighbors": [], 
            "geometry": [
                {"x": i * self.cell_length,"y": j * self.cell_width,"z": k * self.cell_height},
                {"x": (i+1) * self.cell_length,"y": j * self.cell_width,"z": k * self.cell_height},
                {"x": (i+1) * self.cell_length,"y": (j+1) * self.cell_width,"z": k * self.cell_height},
                {"x": i * self.cell_length,"y": (j+1) * self.cell_width,"z": k * self.cell_height}
            ], # cell quad vertices coords
        } for i in range(self.n_cells_length)] for j in range(self.n_cells_width)] for k in range(self.n_floors)]
        
        # Get von Neumann neighbors 
        # HH: get von Neumann neighborhood ids

        # Set core cells to building core cell type
        # HH: set central 4 cells to "core" type
        width_center_1 = math.floor(self.n_cells_width/2) # (odd or even number situation?)
        width_center_2 = width_center_1 + 1
        length_center_1 = math.floor(self.n_cells_length/2)
        length_center_2 = length_center_1 + 1
        for floor in init_building_state:
            floor[width_center_1][length_center_1]["type"] = "core"
            floor[width_center_1][length_center_2]["type"] = "core"
            floor[width_center_2][length_center_1]["type"] = "core"
            floor[width_center_2][length_center_2]["type"] = "core"

        return init_building_state
    
    def render(self, mode="rgb_array"): 
        assert mode in ["human", "rgb_array"], "Invalid mode, must be either 'human' or 'rgb_array'" 

        frame = self.make_screen(cursor=True) 
        bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        if mode == "human":
            cv2.imshow("RL building massing", bgr_array)
            cv2.waitKey(0)
            pass

        return bgr_array if mode == "rgb_array" else self.isopen 
    
    def make_screen(self, cursor: bool=False):        
        fig, ax = plt.subplots(figsize=(10, 8))

        # Add cells to 3D space
        # HH: Add building visualization code here 
        
        reward = float("{0:.2f}".format(self.rwd))
        
        # Title with performance metrics
        title_str = (
            f"Ep {self.eps} | Stp {self.stp} | Rwd {reward}"
        )
        plt.title(title_str, fontsize=14, fontweight='bold')

        # Gridlines 
        ax.grid(True, linestyle='--', color='gray', alpha=0.7)
        ax.set_aspect('equal')

        # Set the layout to be tight for neat packing of the plot elements
        plt.tight_layout(rect=[0, 0, 0.75, 1])

        # Convert the plot to a NumPy array
        frame = plt2arr(fig)
        
        # Close the figure to prevent display issues in some environments
        plt.close(fig)
        
        return frame

    def close(self):
        self.isopen = False
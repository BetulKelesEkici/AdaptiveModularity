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
        #    "courtyard": "#7FC78D",
            "empty": "#E6E9E9",
            "core": "#F0A21B"
        }

        self.types_list = ["builtup", "empty", "core"]
        self.encoded_types = np.linspace(self.min_obs, self.max_obs, len(self.types_list)).tolist()
        # self.orientations_list = ["N", "E", "S", "W"]

        # Define the action space 
        self.action_dim = 4 # what are the different 3 actions?
        #which cells 3 alread (floor, row, column)
        #type
        #orientation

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
        # action = [column_idx, row_idx, floor_idx, cell_type]
        # self.current_action = action
        # HH: reverse action encoding to modify building state object
        column_idx = action[0]
        row_idx = action[1]
        floor_idx = action[2]
        cell_type = action[3]
        # orientation = action[4]

        # Perform the action
        self.perform_action(action)
       
        
        # Action decoding
        column_idx = round(remap(action[0].item(), self.min_action, self.max_action, 0, self.n_cells_length - 1))
        row_idx = round(remap(action[1].item(), self.min_action, self.max_action, 0, self.n_cells_width - 1))
        floor_idx = round(remap(action[2].item(), self.min_action, self.max_action, 0, self.n_floors - 1))
        cell_type_id = round(remap(action[3].item(), self.min_action, self.max_action, 0, len(self.types_list) - 1))  # type id to assign (what type of the cell action sign)
        cell_type_name = self.types_list[cell_type_id]
        # orientation_id = round(remap(orientation.item(), self.min_action, self.max_action, 0, len(self.orientations_list) - 1))  # orientation id to assign (-1.0 to 1.0 remap this to 0 - 3 which has equivalent in the orientation array)
        # orientation_name = self.orientations_list[orientation_id]
        
        def perform_action(self, action):
            # perform action
            # HH: add building state modification code here
            self.building_state[floor_idx][row_idx][column_idx]["cell_type"] = cell_type_name
            #self.building_state[floor_idx][row_idx][column_idx]["orientation"] = orientation_name
            self.detect_and_update_housing_units()

            #evaluation aokeyynd terminal conditions via objects

        # terminate episode when max steps is reached
        truncated = self.stp >= self.max_steps
        self.performance = self.evaluate_building()
        done = self.check_terminal_conditions()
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
    
    def evaluate_building(self, building):
    #design constraints, structural integrity...
    #    raise NotImplementedError
        score = 0
        housing_unit_builtup_counts = {}
        housing_unit_builtup_cells = {}
        empty_cells = []
        terminated = False  # Add a terminated flag to control termination

        for floor in self.building_state:
            for row in floor:
                for cell in row:
                    housing_unit_id = cell["unit_id"]
                    if cell["type"] == "builtup":
                        if housing_unit_id not in housing_unit_builtup_counts:
                            housing_unit_builtup_counts[housing_unit_id] = 0
                            housing_unit_builtup_cells[housing_unit_id] = []

                        housing_unit_builtup_counts[housing_unit_id] += 1
                        housing_unit_builtup_cells[housing_unit_id].append(cell)
                    elif cell["type"] == "empty":
                        empty_cells.append(cell)

        # Detect new and update existing housing units
        new_units = self.detect_and_update_housing_units()

        for unit in new_units:
            score += self.get_reward_for_unit(unit)
        
        for housing_unit_id, cells in housing_unit_builtup_cells.items():
        # Terminal condition: If there's only one builtup cell and it cannot expand into a valid housing unit
            if housing_unit_builtup_counts[housing_unit_id] == 1:
                single_cell = cells[0]
                if not self.can_expand_into_unit(single_cell):
                    terminated = True  # Trigger termination if single cell cannot expand
                    break
                # Check connectivity of builtup cells within the unit
                if not self.are_cells_connected(cells):
                    score -= 1 #(termination should be added??)

                # Check access to vertical core, attempt merge if not accessible
                if not self.has_access_to_core(cells, empty_cells):
                    if not self.try_merge_units_for_core_access(empty_cells):
                        terminated = True  # Terminal condition triggered if merge fails
                        break

        return score, terminated  # Return score and termination flag
    
    def can_expand_into_unit(self, cell):
        neighbors = self.get_horizontal_neighbors(cell, self.building_state)

        # Check if the cell can expand into a valid 2-cell, 3-cell, 4-cell, or 5-cell unit
        for neighbor in neighbors:
            if neighbor["type"] == "empty":
                potential_unit = [cell, neighbor]
                if self.is_valid_merge(potential_unit):
                    return True  # It can expand into a valid unit
        
        return False  # No valid expansion possible
    
    def detect_and_update_housing_units(self):
        processed_cells = set()
        new_units = []

        for floor in self.building_state:
            for row in floor:
                for cell in row:
                    if cell["type"] == "builtup" and cell["id"] not in processed_cells:
                        potential_unit = self.identify_unit_by_typology(cell)
                        if potential_unit:
                            new_unit_id = self.current_housing_unit_id + 1
                            self.current_housing_unit_id = new_unit_id

                            for unit_cell in potential_unit:
                                unit_cell["unit_id"] = new_unit_id
                                processed_cells.add(unit_cell["id"])
                            self.housing_units[new_unit_id] = potential_unit
                            new_units.append(potential_unit)

        return new_units

    def try_merge_units_for_core_access(self, empty_cells):
        # Identify all units that need to be checked for merging
        units_to_merge = [unit_id for unit_id in self.housing_units if not self.has_access_to_core(self.housing_units[unit_id], empty_cells)]
        
        for unit_id in units_to_merge:
            # Try to merge with neighboring units
            if self.attempt_unit_merge(unit_id, empty_cells):
                return True  # Successful merge and core access provided

        return False  # No merge possible, terminal condition

    def attempt_unit_merge(self, unit_id, empty_cells):
        current_unit_cells = self.get_cells_for_unit(unit_id)
        neighbors = self.get_neighbors_for_unit(current_unit_cells)

        for neighbor_unit_id in neighbors:
            neighbor_unit_cells = self.get_cells_for_unit(neighbor_unit_id)

            # Check if merging creates a valid typology and resolves core access
            merged_cells = current_unit_cells + neighbor_unit_cells
            if self.is_valid_merge(merged_cells) and self.has_access_to_core(merged_cells, empty_cells):
                # Calculate the reward difference
                current_unit_reward = self.get_reward_for_unit(current_unit_cells)
                neighbor_unit_reward = self.get_reward_for_unit(neighbor_unit_cells)
                new_unit_reward = self.get_reward_for_unit(merged_cells)

                # Update unit IDs for the merged unit
                for cell in current_unit_cells:
                    cell["unit_id"] = neighbor_unit_id

                # Update the housing unit dictionary
                self.housing_units[neighbor_unit_id] = merged_cells
                del self.housing_units[unit_id]

                # Reward based on the difference
                self.add_reward(new_unit_reward - (current_unit_reward + neighbor_unit_reward))
                return True

        return False
    
    def get_neighbors_for_unit(self, unit_cells):
        # Collect all neighboring units
        neighboring_units = set()

        for cell in unit_cells:
            neighbors = self.get_horizontal_neighbors(cell, self.building_state)

            for neighbor in neighbors:
                if neighbor["type"] == "builtup" and neighbor["unit_id"] is not None and neighbor["unit_id"] not in neighboring_units:
                    neighboring_units.add(neighbor["unit_id"])

        return list(neighboring_units)
    def get_cells_for_unit(self, unit_id):
        # Return all cells that belong to a specific unit_id
        return [c for floor in self.building_state for row in floor for c in row if c["unit_id"] == unit_id]
    
    def is_valid_merge(self, merged_cells):
        # Check the number of cells in the merged unit
        num_cells = len(merged_cells)
        
        # Check if the merged cells form a valid housing unit typology
        if num_cells == 2 and self.is_2_cell_unit(merged_cells):
            return True
        elif num_cells == 3 and self.is_3_cell_unit(merged_cells):
            return True
        elif num_cells == 4 and self.is_4_cell_unit(merged_cells):
            return True
        elif num_cells == 5 and self.is_5_cell_unit(merged_cells):
            return True

        return False
    
    def add_reward(self, reward_difference):
        # Function to add the calculated reward
        self.cumul_rwd += reward_difference

    def get_reward_for_unit(self, unit_cells):
        # Determine the reward based on the size or other characteristics of the unit
        num_cells = len(unit_cells)
        if num_cells == 2:
            return 1  # Reward for 2-cell unit
        elif num_cells == 3:
            return 3  # Reward for 3-cell unit
        elif num_cells == 4:
            return 6  # Reward for 4-cell unit
        elif num_cells == 5:
            return 10  # Reward for 5-cell unit
        return 0

    def is_2_cell_unit(self, cells):
    # 2-cell unit: Check if the two cells are adjacent (horizontally or vertically)
        if len(cells) != 2:
            return False

        cell1, cell2 = cells[0], cells[1]
        return self.are_adjacent(cell1, cell2)

    def is_3_cell_unit(self, cells):
        # 3-cell L-shaped unit: Check if the three cells form an L shape
        if len(cells) != 3:
            return False

        cell1, cell2, cell3 = cells
        return self.form_L_shape([cell1, cell2, cell3])

    def is_4_cell_unit(self, cells):
        # 4-cell square unit: Check if the four cells form a square
        if len(cells) != 4:
            return False

        cell1, cell2, cell3, cell4 = cells
        return self.form_square([cell1, cell2, cell3, cell4])

    def is_5_cell_unit(self, cells):
        # 5-cell unit: Check if the cells form a square with one additional cell adjacent to the square
        if len(cells) != 5:
            return False

        square_cells = cells[:4]
        extra_cell = cells[4]

        return self.form_square(square_cells) and self.is_adjacent_to_square(extra_cell, square_cells)

    def are_adjacent(self, cell1, cell2):
        # Check if two cells are adjacent (either horizontally or vertically)
        return (abs(cell1["row_idx"] - cell2["row_idx"]) == 1 and cell1["column_idx"] == cell2["column_idx"]) or \
            (abs(cell1["column_idx"] - cell2["column_idx"]) == 1 and cell1["row_idx"] == cell2["row_idx"])

    def form_L_shape(self, cells):
        # Check if three cells form an L shape
        cell_positions = [(cell["row_idx"], cell["column_idx"]) for cell in cells]
        cell_positions.sort()

        return (cell_positions[0][0] == cell_positions[1][0] and cell_positions[1][1] == cell_positions[2][1]) or \
            (cell_positions[0][1] == cell_positions[1][1] and cell_positions[1][0] == cell_positions[2][0])

    def form_square(self, cells):
        # Check if four cells form a square
        if len(cells) != 4:
            return False

        rows = sorted([cell["row_idx"] for cell in cells])
        cols = sorted([cell["column_idx"] for cell in cells])

        return rows[0] == rows[1] and rows[2] == rows[3] and cols[0] == cols[2] and cols[1] == cols[3]

    def is_adjacent_to_square(self, extra_cell, square_cells):
        # Check if the extra cell is adjacent to the square
        for cell in square_cells:
            if self.are_adjacent(cell, extra_cell):
                return True
        return False

    def has_access_to_core(self, builtup_cells, empty_cells):
        if not builtup_cells:
            return False

        core_cells = [cell for floor in self.building_state for row in floor for cell in row if cell["type"] == "core"]

        for cell in builtup_cells:
            if self.can_reach_core(cell, core_cells, empty_cells):
                return True

        return False

    def can_reach_core(self, start_cell, core_cells, empty_cells):
        visited = set()
        stack = [start_cell["id"]]

        while stack:
            current_id = stack.pop()
            if current_id not in visited:
                visited.add(current_id)
                current_cell = next(cell for cell in empty_cells + core_cells + [start_cell] if cell["id"] == current_id)
                if current_cell in core_cells:
                    return True
                neighbors = self.get_horizontal_neighbors(current_cell, self.building_state)
                for neighbor in neighbors:
                    if neighbor["type"] in ["empty", "core", "builtup"] and neighbor["id"] not in visited:
                        stack.append(neighbor["id"])

        return False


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
    # Constraint: Housing units must have between 2 and 10 builtup cells per housing unit // if we will go hierarchically need to change this?
    # Constraint: Housing units must have at least 2 courtyard cells per housing unit
    # Constraint: Each housing unit must have access to at least one vertical core cell via empty cells or directly
    #if any housing unit does not have access to vertical core
    #if any courtyard does not access to the outside
    #if any built up cells placed at the top of a empty or courtyard cells 
        

    #def check_terminal_conditions(self, building): (added to evaluate part)
    #    raise NotImplementedError
    #evaluation of the building is not satisfying
    #    if evaluate_building(self,building):
    #        terminated = True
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
            # "orientation": "N", # default orientation is set to north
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
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any
from building import Building
from cell import ACTION_SPACE_CELL_TYPES, CELL_TYPES, BUILTUP_TYPE, CORRIDOR_TYPE, CORE_TYPE, EMPTY_TYPE
import numpy as np
import matplotlib.pyplot as plt
import cv2
from utils import plt2arr

class BuildingMassingEnv(gym.Env):

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        self.NUM_OF_FLOORS = config.get("NUM_OF_FLOORS", 10)
        self.NUM_OF_ROWS = config.get("NUM_OF_ROWS", 10)
        self.NUM_OF_COLUMNS = config.get("NUM_OF_COLUMNS", 10)
        self.MAX_STEPS = config.get("MAX_STEPS", 100)

        # ---- Observation Space ----

        self.NUM_OF_FEATURES = 4 # [cell_type, is_avail_for_corridor, is_avail_for_builtup, group_id]
        self.MAX_HOUSING_UNITS_COUNT = 100 # Adjust if group_id max differs
        # Define per-feature low and high bounds
        feature_lows = np.array([0, 0, 0, 0], dtype=np.float32)
        feature_highs = np.array([1, 1, 1, self.MAX_HOUSING_UNITS_COUNT], dtype=np.float32)

        num_of_cells = self.NUM_OF_FLOORS * self.NUM_OF_ROWS * self.NUM_OF_COLUMNS

        self.observation_space = spaces.Box(
            low = np.concatenate([np.tile(feature_lows, num_of_cells), np.array([0.0], dtype=np.float32)]),
            high = np.concatenate([np.tile(feature_highs, num_of_cells), np.array([1.0], dtype=np.float32)]),
            shape = (num_of_cells * self.NUM_OF_FEATURES + 1,),  # +1 because of current step
            dtype = np.float32
        )

        # ---- Action Space ----

        self.action_space = spaces.MultiDiscrete([
            self.NUM_OF_FLOORS,
            self.NUM_OF_ROWS,
            self.NUM_OF_COLUMNS,
            len(ACTION_SPACE_CELL_TYPES),
        ])

        # ---- State ----

        self.building = Building(self.NUM_OF_FLOORS, self.NUM_OF_ROWS, self.NUM_OF_COLUMNS)

        self.current_episode = 0
        self.current_step = 0

        self.current_building_performance = 0.0
        self.previous_building_performance = 0.0

        self.current_reward = 0.0
        self.cumulative_reward = 0.0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        self.current_episode += 1
        self.current_step = 0
        self.current_reward = 0.0
        self.cumulative_reward = 0.0

        self.current_building_performance = 0.0
        self.previous_building_performance = 0.0

        # Reset the building state
        self.building.reset_building()
        observation = self.get_observation()

        # Return the initial observation

        return observation, {}

    def step(self, action):
        self.current_step += 1

        floor_idx, row_idx, column_idx, cell_type_id = action

        cell_type = ACTION_SPACE_CELL_TYPES[cell_type_id]

        # Perform the action
        action_result = self.building.perform_action(floor_idx, row_idx, column_idx, cell_type)

        reward = 0.0
        terminated = False

        if action_result == "no_available_cell_left":
            reward = -10 * (2 - (self.current_step / self.MAX_STEPS))

            print("No available cell left for the action")
            # print(f"Action: {ACTION_SPACE_CELL_TYPES[cell_type]} | Floor: {floor_idx} | Row: {row_idx} | Column: {column_idx}")
            terminated = True
        elif action_result == "invalid_action":
            reward = reward - 0.2 * ( 1 + (self.current_step / self.MAX_STEPS))
        else:
            if cell_type == BUILTUP_TYPE:
                reward += 1 + 0.05 * ( 2 + (self.current_step / self.MAX_STEPS))
            elif cell_type == CORRIDOR_TYPE:
                reward += 2 + 0.05 * ( 2 + (self.current_step / self.MAX_STEPS))

            self.current_building_performance, terminated_on_action = self.building.evaluate_building(floor_idx)
            if terminated_on_action:
                print("terminated_on_action")
                # print(f"Action: {ACTION_SPACE_CELL_TYPES[cell_type]} | Floor: {floor_idx} | Row: {row_idx} | Column: {column_idx}")
                reward = -10 * (2 - (self.current_step / self.MAX_STEPS))
                terminated = True
            else:
                reward += self.current_building_performance - self.previous_building_performance

            self.previous_building_performance = self.current_building_performance

        truncated = self.current_step >= self.MAX_STEPS
        self.current_reward = reward
        self.cumulative_reward += reward

        observation = self.get_observation()

        if (terminated or truncated):
            print(f"Episode {self.current_episode} terminated after {self.current_step} steps with cumulative reward {self.cumulative_reward}")

        # print(f"Step {self.current_step} | Action: {ACTION_SPACE_CELL_TYPES[cell_type]} | Reward: {reward:2f} | Cumulative Reward: {self.cumulative_reward:2f}")
        return observation, reward, terminated, truncated, {}

    def get_observation(self, log=False):
        obs = np.zeros((self.NUM_OF_FLOORS, self.NUM_OF_ROWS, self.NUM_OF_COLUMNS, self.NUM_OF_FEATURES), dtype=np.float32)
        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for column_idx in range(self.NUM_OF_COLUMNS):
                    cell = self.building.building_state[floor_idx][row_idx][column_idx]

                    obs[floor_idx, row_idx, column_idx] = np.array([
                        CELL_TYPES.index(cell.type),
                        int(cell.is_available_for_corridors),
                        int(cell.is_available_for_builtups),
                        cell.unit_id if cell.unit_id is not None else 0
                    ], dtype=np.float32)
        if log:
            shouldCheck  = input("Press 'q' for resuming! Press Enter to continue...")
            if shouldCheck == "q":
                print("resuming...")
            else:
                while True:
                    # floor = int(input("Enter floor number: "))
                    floor = 0
                    row = int(input("Enter row number: "))
                    column = int(input("Enter column number: "))

                    cell = self.building.building_state[floor][row][column]
                    print(cell)
                    print(obs[floor, row, column])
                    x = input("Press Enter to continue..., 'x' to exit")
                    if x == "x":
                        break

        flat_obs = obs.flatten()
        normalized_step = self.current_step / self.MAX_STEPS
        return np.concatenate([flat_obs, np.array([normalized_step], dtype=np.float32)])

    def render(self, mode="rgb_array"):
        """Render the 2D environment for floor 0 only."""
        assert mode in ["human", "rgb_array"], "Invalid mode, must be either 'human' or 'rgb_array'"

        frame = self._make_screen()
        bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        if mode == "human":
            cv2.imshow("Building Massing Environment (2D - Floor 0)", bgr_array)
            cv2.waitKey(1)
            # self.get_observation(True)
            # input("Last chance! Press Enter to continue...")

        return bgr_array if mode == "rgb_array" else True

    def _make_screen(self):
        """Create a 2D visualization of floor 0."""
        fig, ax = plt.subplots(figsize=(8, 8))
        floor_id = 0

        # Define 2D color grid
        color_grid = np.ones((self.NUM_OF_ROWS, self.NUM_OF_COLUMNS, 4))  # RGBA, default white

        unit_colors = [
            (0/255, 0/255, 205/255),
            (65/255, 105/255, 225/255),
            (123/255, 104/255, 238/255),
            (0/255, 191/255, 255/255),
            (75/255, 0/255, 130/255),
            (138/255, 43/255, 226/255),
        ]

        for row in range(self.NUM_OF_ROWS):
            for col in range(self.NUM_OF_COLUMNS):
                cell = self.building.building_state[floor_id][row][col]

                if cell.type != EMPTY_TYPE:
                    if cell.type == BUILTUP_TYPE:
                        if cell.unit_id is not None:
                            color_index = cell.unit_id % len(unit_colors)
                            color_grid[row, col] = (*unit_colors[color_index], 1.0)
                        else:
                            color_grid[row, col] = (0.8, 0.8, 0.8, 1.0)
                    elif cell.type == CORE_TYPE:
                        color_grid[row, col] = (0.5, 0.5, 0.5, 1.0)
                    elif cell.type == CORRIDOR_TYPE:
                        color_grid[row, col] = (0.7, 0.78, 0.76, 1.0)
                else:
                    color_grid[row, col] = (1.0, 1.0, 1.0, 0.0)  # transparent

        ax.imshow(color_grid, interpolation='none', origin='upper')
        ax.set_xticks(np.arange(self.NUM_OF_COLUMNS + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(self.NUM_OF_ROWS + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="black", linestyle='-', linewidth=0.5)
        ax.tick_params(which="minor", size=0)
        ax.set_xticks([])
        ax.set_yticks([])

        # Title with metrics
        reward = float("{0:.2f}".format(self.current_reward))
        cum_reward = float("{0:.2f}".format(self.cumulative_reward))
        title = f"Episode {self.current_episode} | Step {self.current_step} | Reward {reward} | Cumulative {cum_reward}"
        ax.set_title(title, fontsize=10)

        plt.tight_layout()
        frame = plt2arr(fig)
        plt.close(fig)
        return frame
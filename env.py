import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces import Box
from building import Building
from cell import (
    EMPTY_TYPE,
    CORE_TYPE,
    CORRIDOR_TYPE,
    BUILTUP_TYPE,
    CELL_TYPES,
    ACTION_SPACE_CELL_TYPES,
)
import numpy as np
from typing import Optional, Dict, Any
from env_utils import remap, plt2arr
import matplotlib.pyplot as plt
from matplotlib import use
use("Agg")
import cv2

class BuildingMassingEnv(gym.Env):
    """
    A Gymnasium environment for building massing optimization.
    The environment allows an agent to design building layouts by placing different types of cells
    (empty, core, corridor, built-up) in a 3D grid structure.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        # Environment configuration
        self.config = config
        self.num_floors = config.get("number_of_floors", 10)
        self.num_rows = config.get("number_of_rows", 10)
        self.num_cols = config.get("number_of_columns", 10)
        self.max_steps = config.get("max_steps", 200)

        # Initialize building
        self.building = Building(self.num_floors, self.num_cols, self.num_rows)

        # Action and observation space bounds
        self.min_action = -1.0
        self.max_action = 1.0
        self.min_obs = 0.0
        self.max_obs = 1.0

        # Action space: [floor_idx, row_idx, col_idx, cell_type]
        self.action_space = spaces.Box(
            low=self.min_action,
            high=self.max_action,
            shape=(4,),
            dtype=np.float32
        )

        # Observation space: flattened representation of building state
        # Each cell has 4 values: type, builtup_availability, corridor_availability, unit_id
        self.obs_dim = self.num_floors * self.num_rows * self.num_cols * 4
        self.observation_space = spaces.Box(
            low=self.min_obs,
            high=self.max_obs,
            shape=(self.obs_dim,),
            dtype=np.float32
        )

        # Initialize encoded cell types
        self.encoded_types = np.linspace(
            self.min_obs,
            self.max_obs,
            len(CELL_TYPES)
        ).tolist()

        # Episode tracking
        self.current_step = 0
        self.current_episode = 0
        self.current_reward = 0.0
        self.cumulative_reward = 0.0

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        # print("==== Reset! =====")

        # Reset episode counters
        self.current_episode += 1
        self.current_step = 0
        self.current_reward = 0.0
        self.cumulative_reward = 0.0

        # Reset building state
        self.building.reset_building()

        # Get initial observation and performance
        observation = self._get_observation()
        self.current_performance, _ = self.building.evaluate_building(0, 'reset')
        self.previous_performance = self.current_performance

        return observation, {}

    def step(self, action):
        """Execute one step in the environment."""
        self.current_step += 1

        # Decode action
        floor_idx = self._decode_floor_idx(action[0])
        row_idx = self._decode_row_idx(action[1])
        col_idx = self._decode_col_idx(action[2])
        cell_type = self._decode_cell_type(action[3])

        # Perform action in building
        # print(f"Performing action: {floor_idx}, {row_idx}, {col_idx}, {cell_type}")
        action_result = self.building.perform_action(floor_idx, row_idx, col_idx, cell_type)

        # Get new state
        observation = self._get_observation()

        reward = 0
        done = False

        if action_result == "no_available_cell_left":
            reward = -100
            done = True
        elif action_result == "invalid_action":
            reward -= 0.025
        else:
            if cell_type == BUILTUP_TYPE:
                reward += 1
            elif cell_type == CORRIDOR_TYPE:
                reward += 10
            # Calculate reward
            self.current_performance, done = self.building.evaluate_building(floor_idx, action_result)
            if done:
                reward = -100
            else:
                reward += self.current_performance - self.previous_performance

            self.previous_performance = self.current_performance


            # print("==== Invalid action! ")
        # elif cell_type == BUILTUP_TYPE:
        #     reward = 10
        # elif cell_type == CORRIDOR_TYPE:
        #     reward = 5
        # else:
        #     reward = 0

        # Update tracking variables
        self.current_reward = reward
        self.cumulative_reward += reward

        # Check if episode should terminate
        truncated = self.current_step >= self.max_steps

        return observation, reward, done, truncated, {}

    def _get_observation(self):
        """Convert building state to observation vector."""
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        for floor_idx in range(self.num_floors):
            for row_idx in range(self.num_rows):
                for col_idx in range(self.num_cols):
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]

                    # Encode cell type
                    cell_type_encoding = self.encoded_types[CELL_TYPES.index(cell.type)]

                    # Encode availability
                    builtup_avail = 1.0 if cell.is_available_for_builtups else 0.0
                    corridor_avail = 1.0 if cell.is_available_for_corridors else 0.0

                    # Encode unit ID
                    unit_id = float(cell.unit_id) / max(1, len(self.building.housing_units)) if cell.unit_id is not None else 0.0

                    # Pack into observation
                    obs[idx:idx+4] = [
                        cell_type_encoding,
                        builtup_avail,
                        corridor_avail,
                        unit_id
                    ]
                    idx += 4

        return obs

    def _calculate_reward(self):
        """Calculate reward based on change in performance."""
        return self.current_performance - self.previous_performance

    def _decode_floor_idx(self, action_value):
        """Decode floor index from normalized action value."""
        return round(remap(action_value, self.min_action, self.max_action, 0, self.num_floors - 1))

    def _decode_row_idx(self, action_value):
        """Decode row index from normalized action value."""
        return round(remap(action_value, self.min_action, self.max_action, 0, self.num_rows - 1))

    def _decode_col_idx(self, action_value):
        """Decode column index from normalized action value."""
        return round(remap(action_value, self.min_action, self.max_action, 0, self.num_cols - 1))

    def _decode_cell_type(self, action_value):
        """Decode cell type from normalized action value."""
        type_idx = round(remap(
            action_value,
            self.min_action,
            self.max_action,
            0,
            len(ACTION_SPACE_CELL_TYPES) - 1
        ))
        return ACTION_SPACE_CELL_TYPES[type_idx]

    def render(self, mode="rgb_array"):
        """Render the environment.

        Args:
            mode (str): "human" for displaying the render, "rgb_array" for returning the frame
        """
        assert mode in ["human", "rgb_array"], "Invalid mode, must be either 'human' or 'rgb_array'"

        frame = self._make_screen()
        bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

        if mode == "human":
            cv2.imshow("Building Massing Environment", bgr_array)
            cv2.waitKey(1)  # Wait 1ms

        return bgr_array if mode == "rgb_array" else True

    def _make_screen(self):
        """Create a visualization of the current building state."""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Create arrays for voxel positions and colors
        voxels = np.zeros((self.num_rows, self.num_cols, self.num_floors), dtype=bool)
        colors = np.empty(voxels.shape + (4,))  # RGBA colors

        # Define colors for different units
        unit_colors = [
            (0/255, 0/255, 205/255),      # Deep Blue
            (65/255, 105/255, 225/255),    # Royal Blue
            (123/255, 104/255, 238/255),   # Medium Purple
            (0/255, 191/255, 255/255),     # Deep Sky Blue
            (75/255, 0/255, 130/255),      # Indigo
            (138/255, 43/255, 226/255),    # Blue Violet
        ]

        # Fill voxel and color arrays based on building state
        for floor_idx in range(self.num_floors):
            for row_idx in range(self.num_rows):
                for col_idx in range(self.num_cols):
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]

                    if cell.type != EMPTY_TYPE:
                        voxels[row_idx, col_idx, floor_idx] = True

                        if cell.type == BUILTUP_TYPE:
                            if cell.unit_id is not None:
                                color_index = cell.unit_id % len(unit_colors)
                                colors[row_idx, col_idx, floor_idx] = (*unit_colors[color_index], 1.0)
                            else:
                                colors[row_idx, col_idx, floor_idx] = (0.8, 0.8, 0.8, 1.0)  # Gray
                        elif cell.type == CORE_TYPE:
                            colors[row_idx, col_idx, floor_idx] = (0.5, 0.5, 0.5, 1.0)  # Dark Gray
                        elif cell.type == CORRIDOR_TYPE:
                            colors[row_idx, col_idx, floor_idx] = (0.7, 0.78, 0.76, 1.0)  # Light Gray

        # Plot voxels
        ax.voxels(voxels, facecolors=colors, edgecolor='k', alpha=0.9)

        # Set axis limits and labels
        ax.set_xlim(0, self.num_rows)
        ax.set_ylim(0, self.num_cols)
        ax.set_zlim(0, self.num_floors)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        # Add title with current metrics
        reward = float("{0:.2f}".format(self.current_reward))
        cum_reward = float("{0:.2f}".format(self.cumulative_reward))
        title = f"Episode {self.current_episode} | Step {self.current_step} | Reward {reward} | Cumulative {cum_reward}"
        plt.title(title, fontsize=10, pad=10)

        # Set the view angle
        ax.view_init(elev=30, azim=45)
        plt.tight_layout()

        # Convert plot to numpy array
        frame = plt2arr(fig)
        plt.close(fig)
        return frame

    def close(self):
        """Clean up resources."""
        cv2.destroyAllWindows()
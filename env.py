import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any
from building import Building
from cell import ACTION_SPACE_CELL_TYPES, CELL_TYPES, BUILTUP_TYPE, CORRIDOR_TYPE, CORE_TYPE, EMPTY_TYPE
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
from utils import plt2arr

class BuildingMassingEnv(gym.Env):

    # Unit colors for visualization - blue and purple tones
    UNIT_COLORS = [
        (0/255, 0/255, 205/255, 1.0),        # Blue
        (65/255, 105/255, 225/255, 1.0),     # Royal Blue
        (123/255, 104/255, 238/255, 1.0),    # Medium Slate Blue
        (0/255, 191/255, 255/255, 1.0),      # Deep Sky Blue
        (75/255, 0/255, 130/255, 1.0),       # Indigo
        (138/255, 43/255, 226/255, 1.0),     # Blue Violet
        (72/255, 61/255, 139/255, 1.0),      # Dark Slate Blue
        (106/255, 90/255, 205/255, 1.0),     # Slate Blue
        (30/255, 144/255, 255/255, 1.0),     # Dodger Blue
        (100/255, 149/255, 237/255, 1.0),    # Cornflower Blue
        (147/255, 112/255, 219/255, 1.0),    # Medium Purple
        (153/255, 50/255, 204/255, 1.0),     # Dark Orchid
        (186/255, 85/255, 211/255, 1.0),     # Medium Orchid
        (148/255, 0/255, 211/255, 1.0),      # Dark Violet
        (25/255, 25/255, 112/255, 1.0),      # Midnight Blue
        (95/255, 158/255, 160/255, 1.0),     # Cadet Blue
    ]

    def __init__(self, config: Dict[str, Any]):
        super().__init__()

        self.NUM_OF_FLOORS = config.get("NUM_OF_FLOORS", 10)
        self.NUM_OF_ROWS = config.get("NUM_OF_ROWS", 10)
        self.NUM_OF_COLUMNS = config.get("NUM_OF_COLUMNS", 10)
        self.MAX_STEPS = config.get("MAX_STEPS", 100)

        self.is_paused = False # Flag for space key pause/resume
        self._human_fig = None
        self._human_ax = None
        self._human_instruction_text_artist = None
        self._key_press_handler_id = None # To store the event handler ID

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
            # reward = -2 * (self.current_step / self.MAX_STEPS)
            reward = -2

            # print("No available cell left for the action")
            # print(f"Action: {ACTION_SPACE_CELL_TYPES[cell_type]} | Floor: {floor_idx} | Row: {row_idx} | Column: {column_idx}")
            terminated = True
        elif action_result == "invalid_action":
            # reward = reward - 0.2 * ( 1 + (self.current_step / self.MAX_STEPS))
            reward = ((- 1 / self.NUM_OF_FLOORS) / 10) / 4
        else:
            total_reward, terminated_on_action = self.building.evaluate_building(floor_idx)

            # Update current building performance with total reward
            self.current_building_performance = total_reward

            # if terminated_on_action:
            #     # print("terminated_on_action")
            #     # reward = -2 * (self.current_step / self.MAX_STEPS)
            #     reward = -2
            #     terminated = True
            # else:
            reward += self.current_building_performance - self.previous_building_performance

                # print(f"================================================")
                # print(f"housing_units_reward: {total_housing_units_reward}")
                # print(f"step_performance: {self.current_building_performance - self.previous_building_performance}")
                # print(f"---")
                # print(f"BUILTUP_BONUS: {total_builtup_bonus}")
                # print(f"CORRIDOR_BONUS: {total_corridor_bonus}")
                # print(f"reward: {reward}")

            self.previous_building_performance = self.current_building_performance

        truncated = self.current_step >= self.MAX_STEPS
        self.current_reward = reward
        self.cumulative_reward += reward

        observation = self.get_observation()


        # if (terminated or truncated):
            # print(f"Episode {self.current_episode} terminated after {self.current_step} steps with cumulative reward {self.cumulative_reward}")

        # print(f"Step {self.current_step} | Action: {ACTION_SPACE_CELL_TYPES[cell_type]} | Reward: {reward:2f} | Cumulative Reward: {self.cumulative_reward:2f}")
        return observation, reward, terminated, truncated, {}

    def get_observation(self, log=False):
        obs = np.zeros((self.NUM_OF_FLOORS, self.NUM_OF_ROWS, self.NUM_OF_COLUMNS, self.NUM_OF_FEATURES), dtype=np.float32)
        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for column_idx in range(self.NUM_OF_COLUMNS):
                    cell = self.building.building_state[floor_idx][row_idx][column_idx]

                    obs[floor_idx, row_idx, column_idx, 0] = float(CELL_TYPES.index(cell.type))
                    obs[floor_idx, row_idx, column_idx, 1] = float(cell.is_available_for_corridors) # bools convert to 1.0/0.0
                    obs[floor_idx, row_idx, column_idx, 2] = float(cell.is_available_for_builtups)  # bools convert to 1.0/0.0
                    obs[floor_idx, row_idx, column_idx, 3] = float(cell.unit_id if cell.unit_id is not None else 0)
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

    def _get_existing_unit_ids(self):
        """Get a set of unit IDs that actually exist in the building."""
        existing_units = set()
        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for col_idx in range(self.NUM_OF_COLUMNS):
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]
                    if cell.unit_id is not None:
                        existing_units.add(cell.unit_id)
        return existing_units

    def _create_legend_elements(self, visualization_type="3d"):
        """Create legend elements based on visualization type and existing units."""

        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor=(0.5, 0.5, 0.5), label='Core'),
            plt.Rectangle((0,0),1,1, facecolor=(0.7, 0.78, 0.76), label='Corridor'),
        ]

        # Only add legend elements for units that actually exist in the building
        existing_units = self._get_existing_unit_ids()
        for unit_id in sorted(existing_units):
            color_index = unit_id % len(self.UNIT_COLORS)
            color = self.UNIT_COLORS[color_index]
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color[:3], label=f'Unit {unit_id+1}'))

        return legend_elements

    def _create_reward_text(self):
        """Create reward text string for display."""
        if hasattr(self.building, 'building_reward_by_floors') and self.building.building_reward_by_floors:
            # reward_text_str = "Floor Rewards:\n"
            reward_text_str = "\n"
            for floor_idx, rewards in self.building.building_reward_by_floors.items():
                rbf = rewards.get('housing_units_reward', 0)
                br = rewards.get('builtup_rate', 0)
                cr = rewards.get('corridor_rate', 0)
                bb = rewards.get('builtup_bonus', 0)
                cb = rewards.get('corridor_bonus', 0)
                reward_text_str += f"Floor {floor_idx} - HU: {rbf:.4f} | Builtup: {br:.0f}% -> {bb:.4f} | Corridor: {cr:.0f}% -> {cb:.4f}\n"
            return reward_text_str
        return None

    def _get_plot_title(self):
        """Generate plot title string."""
        reward_val = float(f"{self.current_reward:.4f}")
        cum_reward_val = float(f"{self.cumulative_reward:.4f}")
        return f"Ep {self.current_episode} | St {self.current_step} | R {reward_val} | CumR {cum_reward_val} \n {self._create_reward_text()}"

    def _setup_3d_plot_elements(self, ax):
        """Setup 3D plot elements (labels, limits, aspect ratio)."""
        ax.set_xlabel('Columns')
        ax.set_ylabel('Rows')
        ax.set_zlabel('Floors')
        ax.set_xlim(0, self.NUM_OF_COLUMNS)
        ax.set_ylim(0, self.NUM_OF_ROWS)
        ax.set_zlim(0, self.NUM_OF_FLOORS)
        ax.set_box_aspect([self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, self.NUM_OF_FLOORS])

    def _setup_2d_plot_elements(self, ax):
        """Setup 2D plot elements (labels, limits, grid)."""
        ax.set_xlabel('Columns')
        ax.set_ylabel('Rows')
        ax.set_xlim(0, self.NUM_OF_COLUMNS)
        ax.set_ylim(0, self.NUM_OF_ROWS)
        ax.set_xticks(range(self.NUM_OF_COLUMNS + 1))
        ax.set_yticks(range(self.NUM_OF_ROWS + 1))
        ax.grid(True, alpha=0.8, color='#333333', linewidth=0.8)

    def _add_reward_text_to_plot(self, ax):
        """Add reward text to plot if available."""
        reward_text = self._create_reward_text()
        if reward_text:
            ax.text2D(0.01, 0.99, reward_text, transform=ax.transAxes, fontsize=10,
                     verticalalignment='top', bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgray", alpha=0.7))

    def _add_legend_to_plot(self, ax, visualization_type="3d", bbox_anchor=(1.12, 1.02)):
        """Add legend to plot."""
        legend_elements = self._create_legend_elements(visualization_type)
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=bbox_anchor, fontsize='small')

    def render(self, mode="rgb_array", save_path: Optional[str] = None, angle: str = 'isometric'):
        """Render the 3D environment.
           - 'human' mode: Displays/updates a non-blocking window. Press Space to Pause/Resume simulation.
           - 'rgb_array' mode: Returns the frame as a NumPy array.
        """
        assert mode in ["human", "rgb_array"], "Invalid mode, must be 'human' or 'rgb_array'"

        if mode == "human":
            self._display_interactive_screen()
            if save_path:
                print("Note: 'save_path' is not automatically handled for 'human' rendering mode. Consider saving when execution is paused.")
            return True

        elif mode == "rgb_array":
            if angle == 'isometric':
                frame = self._generate_rgb_array()
                if save_path:
                    bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                    cv2.imwrite(save_path, bgr_array)
                return frame

            elif angle == 'topView':
                # For topView, save individual floor images if save_path is provided
                if save_path:
                    self._save_individual_floor_images(save_path)
                return None
            else:
                raise ValueError(f"Invalid angle: {angle}. Must be 'isometric' or 'topView'.")

        return None

    def _create_visualization_data(self):
        """Create the common visualization data (voxels, colors)."""
        filled = np.zeros((self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, self.NUM_OF_FLOORS), dtype=bool)
        colors_array = np.empty(filled.shape + (4,), dtype=float)

        # Initialize colors_array with a default color to avoid undefined values
        colors_array.fill(0.0)
        colors_array[:, :, :, 3] = 1.0  # Set alpha to 1.0 for all cells

        processed_cells = 0
        non_empty_cells = 0

        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for col_idx in range(self.NUM_OF_COLUMNS):
                    processed_cells += 1
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]

                    if cell.type != EMPTY_TYPE:
                        non_empty_cells += 1
                        filled[col_idx, row_idx, floor_idx] = True

                        if cell.type == BUILTUP_TYPE:
                            if cell.unit_id is not None:
                                color_index = cell.unit_id % len(self.UNIT_COLORS)
                                colors_array[col_idx, row_idx, floor_idx] = self.UNIT_COLORS[color_index]
                            else:
                                colors_array[col_idx, row_idx, floor_idx] = (0.8, 0.8, 0.8, 1.0)
                        elif cell.type == CORE_TYPE:
                            colors_array[col_idx, row_idx, floor_idx] = (0.5, 0.5, 0.5, 1.0)
                        elif cell.type == CORRIDOR_TYPE:
                            colors_array[col_idx, row_idx, floor_idx] = (0.7, 0.78, 0.76, 1.0)
                    else:
                        filled[col_idx, row_idx, floor_idx] = False

        print(f"[DEBUG] Processed {processed_cells} cells, {non_empty_cells} non-empty")
        print(f"[DEBUG] Filled array shape: {filled.shape}, Colors array shape: {colors_array.shape}")
        print(f"[DEBUG] Non-empty cells count from filled array: {np.sum(filled)}")

        return filled, colors_array, self.UNIT_COLORS

    def _create_exploded_visualization_data(self):
        """Create exploded visualization data with vertical spacing between floors."""
        # Explosion parameters - vertical gap between floors (increased for maximum visibility)
        floor_gap = 6  # Number of empty layers between floors - increased from 4 to 8
        exploded_floors = self.NUM_OF_FLOORS + (self.NUM_OF_FLOORS - 1) * floor_gap

        # Create arrays with expanded Z dimension for explosion effect
        filled = np.zeros((self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, exploded_floors), dtype=bool)
        colors_array = np.empty(filled.shape + (4,), dtype=float)

        # Initialize colors_array
        colors_array.fill(0.0)
        colors_array[:, :, :, 3] = 1.0  # Set alpha to 1.0

        processed_cells = 0
        non_empty_cells = 0

        print(f"[DEBUG] Creating exploded view with {exploded_floors} Z layers for {self.NUM_OF_FLOORS} floors")

        for original_floor_idx in range(self.NUM_OF_FLOORS):
            # Calculate the exploded Z position for this floor
            exploded_floor_idx = original_floor_idx * (1 + floor_gap)

            for row_idx in range(self.NUM_OF_ROWS):
                for col_idx in range(self.NUM_OF_COLUMNS):
                    processed_cells += 1
                    cell = self.building.building_state[original_floor_idx][row_idx][col_idx]

                    if cell.type != EMPTY_TYPE:
                        non_empty_cells += 1
                        filled[col_idx, row_idx, exploded_floor_idx] = True

                        if cell.type == BUILTUP_TYPE:
                            if cell.unit_id is not None:
                                color_index = cell.unit_id % len(self.UNIT_COLORS)
                                colors_array[col_idx, row_idx, exploded_floor_idx] = self.UNIT_COLORS[color_index]
                            else:
                                colors_array[col_idx, row_idx, exploded_floor_idx] = (0.8, 0.8, 0.8, 1.0)
                        elif cell.type == CORE_TYPE:
                            colors_array[col_idx, row_idx, exploded_floor_idx] = (0.5, 0.5, 0.5, 1.0)
                        elif cell.type == CORRIDOR_TYPE:
                            colors_array[col_idx, row_idx, exploded_floor_idx] = (0.7, 0.78, 0.76, 1.0)
                    else:
                        filled[col_idx, row_idx, exploded_floor_idx] = False

        print(f"[DEBUG] Exploded view: Processed {processed_cells} cells, {non_empty_cells} non-empty")
        print(f"[DEBUG] Exploded filled array shape: {filled.shape}")
        return filled, colors_array

    def _setup_exploded_3d_plot_elements(self, ax):
        """Setup 3D plot elements for exploded view with adjusted Z limits."""
        ax.set_xlabel('Columns')
        ax.set_ylabel('Rows')
        ax.set_zlabel('Floors (Exploded)')
        ax.set_xlim(0, self.NUM_OF_COLUMNS)
        ax.set_ylim(0, self.NUM_OF_ROWS)

        # Calculate exploded Z dimension (match the increased gap)
        floor_gap = 6  # Updated to match the increased gap
        exploded_floors = self.NUM_OF_FLOORS + (self.NUM_OF_FLOORS - 1) * floor_gap
        ax.set_zlim(0, exploded_floors)

        # Adjust aspect ratio for maximum exploded view visibility
        ax.set_box_aspect([self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, exploded_floors * 0.3])

        # Set optimal view angle for maximum floor plan visibility - very low elevation, angled view
        ax.view_init(elev=15, azim=45)

    def _setup_plot_elements(self, fig, ax):
        """Set up general plot elements (labels, limits, legend, reward text, title, instructions)."""
        # Setup 3D plot elements
        self._setup_3d_plot_elements(ax)

        # Add reward text
        self._add_reward_text_to_plot(ax)

        # Add legend
        self._add_legend_to_plot(ax, visualization_type="3d", bbox_anchor=(1.12, 1.02))

        # Set title
        ax.set_title(self._get_plot_title(), fontsize=10)

        if self._human_instruction_text_artist and self._human_instruction_text_artist in fig.texts:
            self._human_instruction_text_artist.remove()

        if self.is_paused:
            instruction_str = "PAUSED. Press Space to Resume. Interact with graph."
        else:
            instruction_str = "Running. Press Space to Pause/Resume."
        self._human_instruction_text_artist = fig.text(0.02, 0.01, instruction_str, fontsize=9, style='italic', ha='left')

    def _on_key_press(self, event):
        """Callback for key press events on the human-mode figure."""
        print(f"[DEBUG] env.py _on_key_press: Key '{event.key}' received.")
        if event.key == ' ': # Space key
            self.is_paused = not self.is_paused
            if self.is_paused:
                print("[INFO] Simulation Paused. Press Space in plot window to resume.")
            else:
                print("[INFO] Simulation Resumed.")

            # Update instruction text and redraw if figure still exists
            if self._human_fig and plt.fignum_exists(self._human_fig.number) and self._human_ax:
                self._setup_plot_elements(self._human_fig, self._human_ax) # unit_colors not strictly needed if legend doesn't change on pause
                                                                               # but simpler to call for full text refresh.
                                                                               # If legend changes often, pass actual unit_colors.
                self._human_fig.canvas.draw_idle()
        elif event.key == 'escape': # Optional: close window on escape
            if self._human_fig and plt.fignum_exists(self._human_fig.number):
                print("[INFO] Escape key pressed. Closing render window.")
                plt.close(self._human_fig)
                # Resetting human fig components so it's recreated next time
                self._human_fig = None
                self._human_ax = None
                self._human_instruction_text_artist = None
                if self._key_press_handler_id:
                    # This might not be necessary if plt.close() handles disconnection implicitly
                    # but explicit is safer.
                    try:
                        self._human_fig.canvas.mpl_disconnect(self._key_press_handler_id)
                    except Exception as e: # Should be more specific if possible
                        print(f"[DEBUG] Error disconnecting key press handler: {e}")
                    self._key_press_handler_id = None

    def _display_interactive_screen(self):
        """Creates or updates a non-blocking interactive display. Handles pause/resume via Space key."""
        if self._human_fig is None or not plt.fignum_exists(self._human_fig.number):
            print("[DEBUG] env.py _display_interactive_screen: Creating new figure for human mode.")
            self._human_fig = plt.figure(figsize=(12, 10))
            self._human_fig.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.9)
            self._human_ax = self._human_fig.add_subplot(111, projection='3d')

            if self._key_press_handler_id is not None:
                 try: self._human_fig.canvas.mpl_disconnect(self._key_press_handler_id)
                 except: pass # Should not happen here ideally
            self._key_press_handler_id = self._human_fig.canvas.mpl_connect('key_press_event', self._on_key_press)
            print(f"[DEBUG] env.py _display_interactive_screen: Connected key press handler ID: {self._key_press_handler_id}")

            plt.show(block=False) # Initial show is non-blocking
        else:
            print("[DEBUG] env.py _display_interactive_screen: Reusing existing figure, clearing axes.")
            self._human_ax.clear()

        filled, colors_array, unit_colors_list = self._create_visualization_data()
        self._human_ax.voxels(filled, facecolors=colors_array, edgecolor='k', alpha=0.8)
        self._setup_plot_elements(self._human_fig, self._human_ax)

        self._human_fig.canvas.draw_idle()
        plt.pause(0.01) # Short pause to ensure the draw command is processed

        # If paused, enter a loop that blocks further execution until unpaused
        # This loop keeps the GUI responsive.
        while self.is_paused:
            if not self._human_fig or not plt.fignum_exists(self._human_fig.number):
                # Figure was closed (e.g., by escape key or manually)
                print("[INFO] Render window closed while paused. Exiting pause loop.")
                self.is_paused = False # Ensure we are not stuck in a pause state if window is gone
                break
            self._human_fig.canvas.flush_events() # Process GUI events (like space key)
            plt.pause(0.1) # Yield control, keep GUI alive

    def _generate_exploded_rgb_array(self):
        """Creates an exploded isometric view plot offscreen and returns it as a NumPy array."""
        print("[DEBUG] env.py _generate_exploded_rgb_array: Creating temporary figure for exploded RGB array.")
        temp_fig = plt.figure(figsize=(12, 10))
        temp_fig.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.9)
        temp_ax = temp_fig.add_subplot(111, projection='3d')

        # Create exploded visualization data
        filled, colors_array = self._create_exploded_visualization_data()
        temp_ax.voxels(filled, facecolors=colors_array, edgecolor='k', alpha=0.8)

        # Setup 3D plot elements for exploded view
        self._setup_exploded_3d_plot_elements(temp_ax)

        # Add reward text
        self._add_reward_text_to_plot(temp_ax)

        # Add legend
        self._add_legend_to_plot(temp_ax, visualization_type="3d", bbox_anchor=(1.12, 1.02))

        # Set title
        temp_ax.set_title(self._get_plot_title(), fontsize=10)

        frame = plt2arr(temp_fig)
        plt.close(temp_fig)
        print("[DEBUG] env.py _generate_exploded_rgb_array: Closed temporary figure.")
        return frame


    def _generate_rgb_array(self):
        """Creates a plot offscreen and returns it as a NumPy array."""
        print("[DEBUG] env.py _generate_rgb_array: Creating temporary figure for RGB array.")
        temp_fig = plt.figure(figsize=(12, 10))
        temp_fig.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.9)
        temp_ax = temp_fig.add_subplot(111, projection='3d')

        # Create visualization data and render voxels
        filled, colors_array, unit_colors_list = self._create_visualization_data()
        temp_ax.voxels(filled, facecolors=colors_array, edgecolor='k', alpha=0.8)

        # Setup 3D plot elements
        self._setup_3d_plot_elements(temp_ax)

        # Add reward text
        self._add_reward_text_to_plot(temp_ax)

        # Add legend
        self._add_legend_to_plot(temp_ax, visualization_type="3d", bbox_anchor=(1.12, 1.02))

        # Set title
        temp_ax.set_title(self._get_plot_title(), fontsize=10)

        frame = plt2arr(temp_fig)
        plt.close(temp_fig)
        print("[DEBUG] env.py _generate_rgb_array: Closed temporary figure.")
        return frame

    def _generate_single_floor_view(self, floor_idx):
        """Creates a 2D view for a specific floor and returns it as a NumPy array."""
        print(f"[DEBUG] env.py _generate_single_floor_view: Creating view for floor {floor_idx}.")
        temp_fig = plt.figure(figsize=(10, 8))
        temp_fig.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9)
        temp_ax = temp_fig.add_subplot(111)

        # Create 2D arrays for this specific floor
        floor_view_data = np.zeros((self.NUM_OF_ROWS, self.NUM_OF_COLUMNS))
        floor_view_colors = np.zeros((self.NUM_OF_ROWS, self.NUM_OF_COLUMNS, 4))

        # Color mapping for cell types
        cell_type_colors = {
            EMPTY_TYPE: (1.0, 1.0, 1.0, 1.0),  # White for empty
            CORE_TYPE: (0.5, 0.5, 0.5, 1.0),   # Gray for core
            CORRIDOR_TYPE: (0.7, 0.78, 0.76, 1.0),  # Light green for corridor
            BUILTUP_TYPE: (0.8, 0.8, 0.8, 1.0)  # Light gray for builtup
        }

        # Get data for this specific floor only
        for row_idx in range(self.NUM_OF_ROWS):
            for col_idx in range(self.NUM_OF_COLUMNS):
                cell = self.building.building_state[floor_idx][row_idx][col_idx]

                # Set color for this position
                if cell.type == BUILTUP_TYPE and cell.unit_id is not None:
                    color_index = cell.unit_id % len(self.UNIT_COLORS)
                    floor_view_colors[row_idx, col_idx] = self.UNIT_COLORS[color_index]
                else:
                    floor_view_colors[row_idx, col_idx] = cell_type_colors.get(cell.type, (1.0, 1.0, 1.0, 1.0))

        # Create the 2D plot
        temp_ax.imshow(floor_view_colors, origin='lower', extent=[0, self.NUM_OF_COLUMNS, 0, self.NUM_OF_ROWS])

        # Setup 2D plot elements
        self._setup_2d_plot_elements(temp_ax)

        # Add legend
        self._add_legend_to_plot(temp_ax, visualization_type="2d", bbox_anchor=(1.15, 1.02))

        # Set title with floor number
        temp_ax.set_title(f"{self._get_plot_title()} - Floor {floor_idx}", fontsize=10)

        frame = plt2arr(temp_fig)
        plt.close(temp_fig)
        print(f"[DEBUG] env.py _generate_single_floor_view: Closed temporary figure for floor {floor_idx}.")
        return frame

    def _save_individual_floor_images(self, save_path):
        """Save individual floor images with floor numbers in a dedicated folder."""
        import os

        # Split the path to create a folder name
        path_parts = os.path.splitext(save_path)
        base_path = path_parts[0]
        extension = path_parts[1]

        # Create folder name based on the original filename
        folder_name = f"{base_path}_floors"

        # Create the directory if it doesn't exist
        os.makedirs(folder_name, exist_ok=True)
        print(f"[DEBUG] env.py _save_individual_floor_images: Created folder {folder_name}")

        print(f"[DEBUG] env.py _save_individual_floor_images: Saving {self.NUM_OF_FLOORS} floor images to folder.")

        # Store floor frames for collage creation
        floor_frames = []

        for floor_idx in range(self.NUM_OF_FLOORS):
            # Generate floor-specific filename inside the folder
            floor_filename = f"floor_{floor_idx}{extension}"
            floor_save_path = os.path.join(folder_name, floor_filename)

            # Generate the frame for this floor
            floor_frame = self._generate_single_floor_view(floor_idx)
            floor_frames.append(floor_frame)  # Store for collage

            # Save the floor image
            bgr_array = cv2.cvtColor(floor_frame, cv2.COLOR_RGBA2BGR)
            cv2.imwrite(floor_save_path, bgr_array)
            print(f"[DEBUG] env.py _save_individual_floor_images: Saved floor {floor_idx} to {floor_save_path}")

        # Create and save collage of all floors
        collage_filename = f"floors_collage{extension}"
        collage_save_path = os.path.join(folder_name, collage_filename)
        collage_frame = self._create_floors_collage(floor_frames)

        # Save the collage image
        collage_bgr_array = cv2.cvtColor(collage_frame, cv2.COLOR_RGBA2BGR)
        cv2.imwrite(collage_save_path, collage_bgr_array)
        print(f"[DEBUG] env.py _save_individual_floor_images: Saved floors collage to {collage_save_path}")

        # Also save both isometric views in the same folder

        # Save regular isometric view
        isometric_filename = f"isometric{extension}"
        isometric_save_path = os.path.join(folder_name, isometric_filename)
        isometric_frame = self._generate_rgb_array()
        isometric_bgr_array = cv2.cvtColor(isometric_frame, cv2.COLOR_RGBA2BGR)
        cv2.imwrite(isometric_save_path, isometric_bgr_array)
        print(f"[DEBUG] env.py _save_individual_floor_images: Saved regular isometric view to {isometric_save_path}")

        # Save exploded isometric view
        exploded_isometric_filename = f"isometric_exploded{extension}"
        exploded_isometric_save_path = os.path.join(folder_name, exploded_isometric_filename)
        exploded_isometric_frame = self._generate_exploded_rgb_array()
        exploded_isometric_bgr_array = cv2.cvtColor(exploded_isometric_frame, cv2.COLOR_RGBA2BGR)
        cv2.imwrite(exploded_isometric_save_path, exploded_isometric_bgr_array)
        print(f"[DEBUG] env.py _save_individual_floor_images: Saved exploded isometric view to {exploded_isometric_save_path}")

        print(f"[DEBUG] env.py _save_individual_floor_images: Completed saving all floor images, collage, regular isometric, and exploded isometric views to {folder_name}.")

    def _create_floors_collage(self, floor_frames):
        """Create a collage of all floor images arranged in a grid."""
        import math

        num_floors = len(floor_frames)
        if num_floors == 0:
            return np.zeros((100, 100, 4), dtype=np.uint8)

        # Calculate grid dimensions - try to make it as square as possible
        cols = int(math.ceil(math.sqrt(num_floors)))
        rows = int(math.ceil(num_floors / cols))

        print(f"[DEBUG] env.py _create_floors_collage: Creating {rows}x{cols} grid for {num_floors} floors.")

        # Get dimensions of individual floor images
        sample_frame = floor_frames[0]
        floor_height, floor_width = sample_frame.shape[:2]

        # Create the collage canvas
        collage_height = rows * floor_height
        collage_width = cols * floor_width
        collage = np.ones((collage_height, collage_width, 4), dtype=np.uint8) * 255  # White background

        # Place each floor image in the grid
        for idx, floor_frame in enumerate(floor_frames):
            row = idx // cols
            col = idx % cols

            y_start = row * floor_height
            y_end = y_start + floor_height
            x_start = col * floor_width
            x_end = x_start + floor_width

            collage[y_start:y_end, x_start:x_end] = floor_frame

        print(f"[DEBUG] env.py _create_floors_collage: Created collage of size {collage_height}x{collage_width}.")
        return collage

    def close(self):
        """Close any open Matplotlib figures and OpenCV windows."""
        if self._human_fig and plt.fignum_exists(self._human_fig.number):
            print("[DEBUG] env.py close: Closing persistent human figure.")
            if self._key_press_handler_id:
                try: self._human_fig.canvas.mpl_disconnect(self._key_press_handler_id)
                except Exception as e: print(f"[DEBUG] Error disconnecting key press handler during close: {e}")
                self._key_press_handler_id = None
            plt.close(self._human_fig)
        self._human_fig = None
        self._human_ax = None
        self._human_instruction_text_artist = None
        plt.close('all')
        cv2.destroyAllWindows()
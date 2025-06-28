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
            reward = -0.1

            _, total_builtup_bonus, total_corridor_bonus = self.building.get_total_rewards()

            reward += total_builtup_bonus
            reward += total_corridor_bonus

        else:
            total_reward_by_floor, total_builtup_bonus, total_corridor_bonus, terminated_on_action = self.building.evaluate_building(floor_idx)

            # Update current building performance with total reward
            self.current_building_performance = total_reward_by_floor

            if terminated_on_action:
                # print("terminated_on_action")
                # reward = -2 * (self.current_step / self.MAX_STEPS)
                reward = -2
                terminated = True
            else:
                reward += self.current_building_performance - self.previous_building_performance
                reward += total_builtup_bonus
                reward += total_corridor_bonus

                # print(f"================================================")
                # print(f"reward_by_floor: {total_reward_by_floor}")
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

    def render(self, mode="rgb_array", save_path: Optional[str] = None):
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
            frame = self._generate_rgb_array()
            if save_path:
                bgr_array = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                cv2.imwrite(save_path, bgr_array)
            return frame
        return None

    def _create_visualization_data(self):
        """Create the common visualization data (voxels, colors)."""
        filled = np.zeros((self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, self.NUM_OF_FLOORS), dtype=bool)
        colors_array = np.empty(filled.shape + (4,), dtype=float)
        unit_colors_list = [
            (0/255, 0/255, 205/255, 1.0), (65/255, 105/255, 225/255, 1.0),
            (123/255, 104/255, 238/255, 1.0), (0/255, 191/255, 255/255, 1.0),
            (75/255, 0/255, 130/255, 1.0), (138/255, 43/255, 226/255, 1.0),
        ]
        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for col_idx in range(self.NUM_OF_COLUMNS):
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]
                    if cell.type != EMPTY_TYPE:
                        filled[col_idx, row_idx, floor_idx] = True
                        if cell.type == BUILTUP_TYPE:
                            if cell.unit_id is not None:
                                color_index = cell.unit_id % len(unit_colors_list)
                                colors_array[col_idx, row_idx, floor_idx] = unit_colors_list[color_index]
                            else:
                                colors_array[col_idx, row_idx, floor_idx] = (0.8, 0.8, 0.8, 1.0)
                        elif cell.type == CORE_TYPE:
                            colors_array[col_idx, row_idx, floor_idx] = (0.5, 0.5, 0.5, 1.0)
                        elif cell.type == CORRIDOR_TYPE:
                            colors_array[col_idx, row_idx, floor_idx] = (0.7, 0.78, 0.76, 1.0)
                    else:
                        filled[col_idx, row_idx, floor_idx] = False
        return filled, colors_array, unit_colors_list

    def _setup_plot_elements(self, fig, ax, unit_colors):
        """Set up general plot elements (labels, limits, legend, reward text, title, instructions)."""
        ax.set_xlabel('Columns')
        ax.set_ylabel('Rows')
        ax.set_zlabel('Floors')
        ax.set_xlim(0, self.NUM_OF_COLUMNS)
        ax.set_ylim(0, self.NUM_OF_ROWS)
        ax.set_zlim(0, self.NUM_OF_FLOORS)
        ax.set_box_aspect([self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, self.NUM_OF_FLOORS])

        if hasattr(self.building, 'building_reward_by_floors') and self.building.building_reward_by_floors:
            reward_text_str = "Floor Rewards:\n"
            for floor_idx, rewards in self.building.building_reward_by_floors.items():
                rbf, br, cr, bb, cb = rewards.get('reward_by_floor',0),rewards.get('builtup_rate',0),rewards.get('corridor_rate',0),rewards.get('builtup_bonus',0),rewards.get('corridor_bonus',0)
                reward_text_str += f"F{floor_idx}: R: {rbf:.1f} | B: {br:.0f}% -> {bb:.1f} | C: {cr:.0f}% -> {cb:.1f}\n"
            ax.text2D(0.01, 0.99, reward_text_str, transform=ax.transAxes, fontsize=10,
                     verticalalignment='top', bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgray", alpha=0.7))

        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor=(0.8, 0.8, 0.8), label='Builtup'),
            plt.Rectangle((0,0),1,1, facecolor=(0.5, 0.5, 0.5), label='Core'),
            plt.Rectangle((0,0),1,1, facecolor=(0.7, 0.78, 0.76), label='Corridor'),
        ]
        for i, color in enumerate(unit_colors):
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color[:3], label=f'Unit {i+1}'))
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.12, 1.02), fontsize='small')

        reward_val = float("{0:.2f}".format(self.current_reward))
        cum_reward_val = float("{0:.2f}".format(self.cumulative_reward))
        plot_title = f"Ep {self.current_episode} | Step {self.current_step} | R {reward_val} | CumR {cum_reward_val}"
        ax.set_title(plot_title, fontsize=10)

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
                self._setup_plot_elements(self._human_fig, self._human_ax, []) # unit_colors not strictly needed if legend doesn't change on pause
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
        self._setup_plot_elements(self._human_fig, self._human_ax, unit_colors_list)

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

    def _generate_rgb_array(self):
        """Creates a plot offscreen and returns it as a NumPy array."""
        print("[DEBUG] env.py _generate_rgb_array: Creating temporary figure for RGB array.")
        temp_fig = plt.figure(figsize=(12, 10))
        temp_fig.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.9)
        temp_ax = temp_fig.add_subplot(111, projection='3d')

        filled, colors_array, unit_colors_list = self._create_visualization_data()
        temp_ax.voxels(filled, facecolors=colors_array, edgecolor='k', alpha=0.8)

        # Simplified setup for RGB array (no interactive text management needed for temp figure)
        temp_ax.set_xlabel('Columns')
        temp_ax.set_ylabel('Rows')
        temp_ax.set_zlabel('Floors')
        temp_ax.set_xlim(0, self.NUM_OF_COLUMNS)
        temp_ax.set_ylim(0, self.NUM_OF_ROWS)
        temp_ax.set_zlim(0, self.NUM_OF_FLOORS)
        temp_ax.set_box_aspect([self.NUM_OF_COLUMNS, self.NUM_OF_ROWS, self.NUM_OF_FLOORS])
        if hasattr(self.building, 'building_reward_by_floors') and self.building.building_reward_by_floors:
            reward_text_str = "Floor Rewards:\n"
            for floor_idx, rewards in self.building.building_reward_by_floors.items():
                rbf, br, cr, bb, cb = rewards.get('reward_by_floor',0),rewards.get('builtup_rate',0),rewards.get('corridor_rate',0),rewards.get('builtup_bonus',0),rewards.get('corridor_bonus',0)
                reward_text_str += f"F{floor_idx}: R: {rbf:.1f} | B: {br:.0f}% -> {bb:.1f} | C: {cr:.0f}% -> {cb:.1f}\n"
            temp_ax.text2D(0.01, 0.99, reward_text_str, transform=temp_ax.transAxes, fontsize=10,
                         verticalalignment='top', bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgray", alpha=0.7))
        legend_elements = [plt.Rectangle((0,0),1,1,fc=(.8,.8,.8),label='Builtup'), plt.Rectangle((0,0),1,1,fc=(.5,.5,.5),label='Core'), plt.Rectangle((0,0),1,1,fc=(.7,.78,.76),label='Corridor')]
        for i,color in enumerate(unit_colors_list): legend_elements.append(plt.Rectangle((0,0),1,1,fc=color[:3],label=f'Unit {i+1}'))
        temp_ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.12, 1.02), fontsize='small')
        reward_val, cum_reward_val = float(f"{self.current_reward:.2f}"), float(f"{self.cumulative_reward:.2f}")
        temp_ax.set_title(f"Ep {self.current_episode} | St {self.current_step} | R {reward_val} | CumR {cum_reward_val}", fontsize=10)

        frame = plt2arr(temp_fig)
        plt.close(temp_fig)
        print("[DEBUG] env.py _generate_rgb_array: Closed temporary figure.")
        return frame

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
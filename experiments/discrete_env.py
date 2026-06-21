"""Flat-Discrete action-space variant of the building massing environment.

The base ``BuildingMassingEnv`` uses a ``MultiDiscrete([floor, row, col, type])``
action space. That factorization stabilizes gradients but makes precise,
per-cell action masking impossible (a per-axis mask cannot express that one
specific (floor, row, col) cell is unavailable while its row/column neighbors
are available).

This subclass re-encodes the same decision as a single flat ``Discrete`` action
(one index per (floor, row, col, cell-type)), which lets us expose an exact
``action_masks()`` built from the environment's existing per-cell availability
flags — enabling MaskablePPO. It is otherwise identical to the base env: same
observation space, same reward (PBRS, gamma=1) via the inherited
``_resolve_action`` helper, same CA placement rules.
"""

import numpy as np
from gymnasium import spaces

from env import BuildingMassingEnv
from cell import ACTION_SPACE_CELL_TYPES, EMPTY_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE


class BuildingMassingDiscreteEnv(BuildingMassingEnv):
    """Same environment, flat Discrete action space + action masking support."""

    def __init__(self, config):
        super().__init__(config)

        self.NUM_OF_CELL_TYPES = len(ACTION_SPACE_CELL_TYPES)  # 2: [corridor/hall, builtup]
        self.N_ACTIONS = (
            self.NUM_OF_FLOORS * self.NUM_OF_ROWS * self.NUM_OF_COLUMNS * self.NUM_OF_CELL_TYPES
        )
        # Override only the action space; observation space stays as the base.
        self.action_space = spaces.Discrete(self.N_ACTIONS)

    # ---- index <-> (floor, row, col, type) bijection ----

    def decode(self, action_idx):
        action_idx = int(action_idx)
        type_id = action_idx % self.NUM_OF_CELL_TYPES
        rem = action_idx // self.NUM_OF_CELL_TYPES
        col = rem % self.NUM_OF_COLUMNS
        rem = rem // self.NUM_OF_COLUMNS
        row = rem % self.NUM_OF_ROWS
        floor = rem // self.NUM_OF_ROWS
        return floor, row, col, type_id

    def encode(self, floor, row, col, type_id):
        return (
            ((floor * self.NUM_OF_ROWS + row) * self.NUM_OF_COLUMNS + col)
            * self.NUM_OF_CELL_TYPES
            + type_id
        )

    def step(self, action):
        self.current_step += 1

        floor_idx, row_idx, column_idx, type_id = self.decode(action)
        cell_type = ACTION_SPACE_CELL_TYPES[type_id]

        reward, terminated, _action_result = self._resolve_action(
            floor_idx, row_idx, column_idx, cell_type
        )

        truncated = self.current_step >= self.MAX_STEPS
        self.current_reward = reward
        self.cumulative_reward += reward

        observation = self.get_observation()
        return observation, reward, terminated, truncated, {}

    # ---- masking ----

    def action_masks(self):
        """Boolean mask over the flat action space: True == valid placement.

        type index 0 == corridor/hall (uses is_available_for_corridors),
        type index 1 == builtup       (uses is_available_for_builtups).
        Availability flags are only ever True on empty cells (the env clears
        them when a cell is filled), so they fully encode validity.
        """
        mask = np.zeros(self.N_ACTIONS, dtype=bool)
        corridor_type_id = ACTION_SPACE_CELL_TYPES.index(CORRIDOR_TYPE)
        builtup_type_id = ACTION_SPACE_CELL_TYPES.index(BUILTUP_TYPE)

        for floor_idx in range(self.NUM_OF_FLOORS):
            for row_idx in range(self.NUM_OF_ROWS):
                for col_idx in range(self.NUM_OF_COLUMNS):
                    cell = self.building.building_state[floor_idx][row_idx][col_idx]
                    if cell.type != EMPTY_TYPE:
                        continue
                    if cell.is_available_for_corridors:
                        mask[self.encode(floor_idx, row_idx, col_idx, corridor_type_id)] = True
                    if cell.is_available_for_builtups:
                        mask[self.encode(floor_idx, row_idx, col_idx, builtup_type_id)] = True

        # No valid actions left (building full): allow all so MaskablePPO can
        # still sample. That step returns "no_available_cell_left" -> terminate.
        if not mask.any():
            mask[:] = True
        return mask

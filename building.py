import random
from cell import Cell, EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE
from housing_unit import Housing_unit
from utils import has_non_empty_list
from housing_unit_calculation import calculate_best_iou_placement

class Building:
    MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT = 6

    def __init__(self, number_of_floors, number_of_rows, number_of_columns, random_core=False):
        self.number_of_floors = number_of_floors
        self.number_of_rows = number_of_rows
        self.number_of_columns = number_of_columns
        # When True, the 2x2 core is placed at a random position each time the
        # building is (re)initialized; when False it stays fixed (default,
        # preserves the original behavior).
        self.random_core = random_core
        self.total_cell_count = self.number_of_floors * self.number_of_rows * self.number_of_columns
        self.housing_units = {}
        # Per-instance housing-unit id counter (see Housing_unit). Avoids the
        # cross-env corruption a shared class counter caused when several envs
        # live in one process (e.g. DummyVecEnv, or a train+eval env pair).
        self._next_unit_id = 1
        self.available_cells_for_builtups = self.init_initial_available_cells()
        self.available_cells_for_corridors = self.init_initial_available_cells()
        self.building_state = self.make_init_building_state()
        self.building_reward_by_floors = {}

    def make_init_building_state(self):
        init_building_state = [
            [
                [
                    Cell(EMPTY_TYPE, floor_idx, row_idx, column_idx, None)
                    for column_idx in range(self.number_of_columns)
                ]
                for row_idx in range(self.number_of_rows)
            ]
            for floor_idx in range(self.number_of_floors)
        ]

        self.init_core_cells(init_building_state)

        return init_building_state

    def init_initial_available_cells(self):
        return {floor_idx: [] for floor_idx in range(self.number_of_floors)}

    def init_core_cells(self,init_building_state):

        # Top-left corner of the 2x2 core square
        # Max row index for top-left is self.number_of_rows - 1 (last index) - 1 (for square height of 2) = self.number_of_rows - 2
        # Max col index for top-left is self.number_of_columns - 1 (last index) - 1 (for square width of 2) = self.number_of_columns - 2
        # rand_row_start = random.randint(0, self.number_of_rows - 2)
        # rand_col_start = random.randint(0, self.number_of_columns - 2)

        # rand_row_start = random.randint(2, self.number_of_rows - 4)
        # rand_col_start = random.randint(2, self.number_of_columns - 4)


        if self.random_core:
            # Top-left of the 2x2 core, kept fully inside the lattice.
            rand_row_start = random.randint(0, self.number_of_rows - 2)
            rand_col_start = random.randint(0, self.number_of_columns - 2)
        else:
            rand_row_start = 4
            rand_col_start = 4

        core_cell_coordinates = [
            (rand_row_start, rand_col_start),
            (rand_row_start, rand_col_start + 1),
            (rand_row_start + 1, rand_col_start),
            (rand_row_start + 1, rand_col_start + 1),
        ]

        for floor in init_building_state:
            for r_idx, c_idx in core_cell_coordinates:
                cell = floor[r_idx][c_idx]
                cell.update_cell_type(CORE_TYPE)
                self.init_set_neigbors_availability(cell, init_building_state)

    def init_set_neigbors_availability(self, core_cell, building_state):
        horizontal_neighbors = self.get_horizontal_neighbors(core_cell, building_state)
        for neighbor_cell in horizontal_neighbors:
            if neighbor_cell.type != CORE_TYPE:
                neighbor_cell.set_availability_for_builtups(True)
                neighbor_cell.set_availability_for_corridors(True)
                self.available_cells_for_builtups[neighbor_cell.floor_idx].append(neighbor_cell)
                self.available_cells_for_corridors[neighbor_cell.floor_idx].append(neighbor_cell)

    def perform_action(self, floor_idx, row_idx, column_idx, new_type):
        current_cell = self.building_state[floor_idx][row_idx][column_idx]

        if has_non_empty_list(self.available_cells_for_builtups) == False and has_non_empty_list(self.available_cells_for_corridors) == False:
            return "no_available_cell_left"

        if current_cell.type == EMPTY_TYPE:
            if new_type == BUILTUP_TYPE and current_cell.is_available_for_builtups:
                current_cell.update_cell_type(new_type)
                self.update_housing_units(current_cell)
                self.set_floor_availability(floor_idx)

            elif new_type == CORRIDOR_TYPE and current_cell.is_available_for_corridors:
                current_cell.update_cell_type(new_type)
                self.set_floor_availability(floor_idx)
            else:
                return "invalid_action" # TODO : ASGARD - maybe another error code
        else :
            return "invalid_action"

    def set_floor_availability(self, floor_idx):
        self.available_cells_for_builtups[floor_idx] = []
        self.available_cells_for_corridors[floor_idx] = []

        for row in self.building_state[floor_idx]:
            for cell in row:
                cell.set_availability_for_builtups(False)
                cell.set_availability_for_corridors(False)
                if cell.type == EMPTY_TYPE:
                    neighbors = self.get_horizontal_neighbors(cell, self.building_state)

                    if any(  neighbor.type in (CORE_TYPE, CORRIDOR_TYPE) for neighbor in neighbors):
                        cell.set_availability_for_corridors(True)
                        self.available_cells_for_corridors[floor_idx].append(cell)
                        cell.set_availability_for_builtups(True)
                        self.available_cells_for_builtups[floor_idx].append(cell)
                    else:
                        can_extend_builtup = any(
                            neighbor_cell.type == BUILTUP_TYPE and
                            len(self.get_housing_unit_by_id(neighbor_cell.unit_id).cells) < self.MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT
                            for neighbor_cell in neighbors
                        )
                        if can_extend_builtup:
                            cell.set_availability_for_builtups(True)
                            self.available_cells_for_builtups[floor_idx].append(cell)

    def update_housing_units(self, current_cell):

        has_any_hu_on_floor = any(
            hu.floor == current_cell.floor_idx for hu in self.housing_units.values()
        )

        if not has_any_hu_on_floor:
            self.create_new_housing_unit(current_cell)
            return # Exit early if a new unit was created

        horizontal_neighbors = self.get_horizontal_neighbors(
            current_cell, self.building_state
        )

        # If we reach here, there are HUs on the floor. Proceed to find neighbors to join.
        neighbor_housing_units = []
        horizontal_builtup_neighbors = [
            neighbor for neighbor in horizontal_neighbors if neighbor.type == BUILTUP_TYPE
        ]

        for builtup_neighbor in horizontal_builtup_neighbors:
            neighbor_housing_unit = self.get_housing_unit_by_id(
                builtup_neighbor.unit_id
            )
            if (
                neighbor_housing_unit not in neighbor_housing_units
                and len(neighbor_housing_unit.cells)
                < self.MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT
            ):
                neighbor_housing_units.append(neighbor_housing_unit)

        if not neighbor_housing_units:
            self.create_new_housing_unit(current_cell)
        else:
            decided_housing_unit = self.decide_housing_unit_to_append(current_cell, neighbor_housing_units)
            if decided_housing_unit is not None: # Check if a unit was actually decided
                decided_housing_unit.append_cell(current_cell)
            else:
                self.create_new_housing_unit(current_cell)

    def create_new_housing_unit(self, cell):
        new_housing_unit = Housing_unit(cell.floor_idx, self._next_unit_id)
        self._next_unit_id += 1
        new_housing_unit.append_cell(cell)
        self.housing_units[new_housing_unit.id] = new_housing_unit

    def get_housing_unit_by_id(self, id):
        return self.housing_units[id]

    def decide_housing_unit_to_append(self, cell_to_append, neighbor_housing_units):

        if len(neighbor_housing_units) == 0:
            return None
        elif len(neighbor_housing_units) == 1:
            return neighbor_housing_units[0]
        else:
            # tek cell li housing unit neighborlari sec
            one_cell_housing_units_terminal_condition = []

            for neighbor_housing_unit in neighbor_housing_units:
                if len(neighbor_housing_unit.cells) == 1:
                    horizontal_neighbors = self.get_horizontal_neighbors(neighbor_housing_unit.cells[0], self.building_state)
                    # Check for no empty horizontal neighbors
                    if not any(neighbor.type == EMPTY_TYPE for neighbor in horizontal_neighbors):
                        one_cell_housing_units_terminal_condition.append(neighbor_housing_unit)

            if len(one_cell_housing_units_terminal_condition) == 1:
                return one_cell_housing_units_terminal_condition[0]

            elif len(one_cell_housing_units_terminal_condition) > 1:
                return random.choice(one_cell_housing_units_terminal_condition)

            else:
                neighbor_housing_units_cuboid_rates = []

                for neighbor_housing_unit in neighbor_housing_units:
                    temp_housing_unit_cells = neighbor_housing_unit.cells.copy()
                    temp_housing_unit_cells.append(cell_to_append)
                    candidate_housing_unit_cuboid_rate = self.calculate_housing_unit_cuboid_rate_2(temp_housing_unit_cells)

                    neighbor_housing_units_cuboid_rates.append(
                        {
                            "housing_unit": neighbor_housing_unit,
                            "cuboid_rate": candidate_housing_unit_cuboid_rate,
                        }
                    )
                # Use max() to find the best housing unit based on cuboid rate
                if not neighbor_housing_units_cuboid_rates: # Should not happen if logic is correct
                    return None # Or handle error appropriately
                best_candidate = max(neighbor_housing_units_cuboid_rates, key=self.cuboid_rate_sort_key)
                return best_candidate["housing_unit"]

    def cuboid_rate_sort_key(self, item):
        return item["cuboid_rate"]

    def calculate_housing_unit_cuboid_rate_2(self, housing_unit_cells):

        if len(housing_unit_cells) == 2:
            return 1
        elif len(housing_unit_cells) == 3:
            return calculate_best_iou_placement(housing_unit_cells, (2, 2))
        elif len(housing_unit_cells) == 4:
            return calculate_best_iou_placement(housing_unit_cells, (2, 2))
        elif len(housing_unit_cells) == 5:
            return calculate_best_iou_placement(housing_unit_cells, (3, 2))
        elif len(housing_unit_cells) == 6:
            return calculate_best_iou_placement(housing_unit_cells, (3, 2))
        else:
            return 0

    # ========== EVALUATION ==========

    def evaluate_building(self, floor_idx):

        floor_housing_units_reward, terminated = self.evaluate_current_floor_housing_units(floor_idx)

        builtup_bonus, corridor_bonus, builtup_rate, corridor_rate = self.calculate_builtup_and_corridor_rates(floor_idx)

        self.building_reward_by_floors[floor_idx] = {
            "housing_units_reward": floor_housing_units_reward,
            "builtup_rate": builtup_rate,
            "corridor_rate": corridor_rate,
            "builtup_bonus": builtup_bonus,
            "corridor_bonus": corridor_bonus,
        }


        total_reward = self.get_total_reward()

        # ==============================

        # Pyramid Type
        # her kat 0.1
        # en alt kat 0.1
        # alti dolu mu diye bak


        return total_reward, terminated

    def get_total_reward(self):
        total_housing_units_reward = 0
        total_builtup_bonus = 0
        total_corridor_bonus = 0

        for floor_data in self.building_reward_by_floors.values():
            total_housing_units_reward += floor_data["housing_units_reward"]
            total_builtup_bonus += floor_data["builtup_bonus"]
            total_corridor_bonus += floor_data["corridor_bonus"]

        return total_housing_units_reward + total_builtup_bonus + total_corridor_bonus

    def calculate_builtup_and_corridor_rates(self, floor_idx):
        # Calculate builtup rate and corridor rate for the specific floor
        builtup_rate, corridor_rate = self.calculate_floor_rates(floor_idx)

        # Add bonus rewards based on rate ranges
        builtup_bonus = 0.0
        corridor_bonus = 0.0

        if builtup_rate <= 50:
            builtup_bonus = (1 / self.number_of_floors) * (builtup_rate / 50)
        elif 50 < builtup_rate <= 80:
            builtup_bonus = (1 / self.number_of_floors) # + ((1 / self.number_of_floors) * ((builtup_rate - 50) / 30) )

        if corridor_rate < 10:
            corridor_bonus = (1 / self.number_of_floors) * (corridor_rate / 10)
        elif 10 <= corridor_rate <= 20:
            corridor_bonus = (1 / self.number_of_floors)
            # print(f"Corridor rate {corridor_rate}% is within optimal range [10-20]. Adding bonus: {corridor_bonus}")

        return builtup_bonus, corridor_bonus, builtup_rate, corridor_rate

    def calculate_floor_rates(self, floor_idx):
        """Calculate builtup rate and corridor rate for a specific floor."""
        total_cells = self.number_of_rows * self.number_of_columns
        builtup_count = 0
        corridor_count = 0

        for row in self.building_state[floor_idx]:
            for cell in row:
                if cell.type == BUILTUP_TYPE:
                    builtup_count += 1
                elif cell.type == CORRIDOR_TYPE:
                    corridor_count += 1

        builtup_rate = (builtup_count / total_cells) * 100
        corridor_rate = (corridor_count / total_cells) * 100

        return builtup_rate, corridor_rate

    def evaluate_current_floor_housing_units(self, current_cell_floor_idx):
        terminated = False
        floor_reward = 0
        current_floor_housing_units = [
            housing_unit
            for housing_unit in self.housing_units.values()
            if housing_unit.floor == current_cell_floor_idx
        ]

        for housing_unit in current_floor_housing_units:
            floor_reward += self.get_reward_for_unit(housing_unit)

            # if len(housing_unit.cells) == 1:
            #     horizontal_neighbors = self.get_horizontal_neighbors(housing_unit.cells[0], self.building_state)
            #     # Optimized check for no empty horizontal neighbors
            #     if not any(neighbor.type == EMPTY_TYPE for neighbor in horizontal_neighbors):
            #         terminated = True

        return floor_reward, terminated

    def get_reward_for_unit(self, housing_unit):
        if len(housing_unit.cells) > 1:
            # 0.6 building rate icin 50-80 arasindaki random bi degerden geliyor %60 olarak :)
            cuboid_rate = self.calculate_housing_unit_cuboid_rate_2(housing_unit.cells)
            return cuboid_rate / ((self.total_cell_count * 0.6) / self.MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT)
        return 0

    def get_horizontal_neighbors(self, cell, building_state):
        horizontal_neighbors = []
        floor_idx, row_idx, column_idx = cell.floor_idx, cell.row_idx, cell.column_idx
        num_rows = self.number_of_rows
        num_cols = self.number_of_columns

        if 0 <= row_idx + 1 < num_rows:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx + 1][column_idx]
            )

        if 0 <= row_idx - 1 < num_rows:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx - 1][column_idx]
            )

        if 0 <= column_idx + 1 < num_cols:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx][column_idx + 1]
            )

        if 0 <= column_idx - 1 < num_cols:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx][column_idx - 1]
            )

        return horizontal_neighbors

    def print_floor_state(self, floor_idx=0):
        floor_state = self.building_state[floor_idx]

        for row in floor_state:
            for cell in row:
                print(cell.get_cell_visual(), end="")
            print()

    def reset_building(self):
        self._next_unit_id = 1
        Cell.last_cell_id = 0  # cell.id is unused downstream; harmless to share
        self.housing_units = {}
        self.available_cells_for_builtups = self.init_initial_available_cells()
        self.available_cells_for_corridors = self.init_initial_available_cells()
        self.building_state = self.make_init_building_state()
        self.building_reward_by_floors = {}

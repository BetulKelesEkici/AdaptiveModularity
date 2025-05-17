import math
import random
from cell import Cell, EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE
from housing_unit import Housing_unit
from utils import has_non_empty_list
from housing_unit_calculation import calculate_best_iou_placement

class Building:
    MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT = 6

    def __init__(self, number_of_floors, number_of_rows, number_of_columns):
        self.number_of_floors = number_of_floors
        self.number_of_rows = number_of_rows
        self.number_of_columns = number_of_columns
        self.housing_units = []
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

        init_building_state = self.init_core_cells(init_building_state)

        return init_building_state

    def init_initial_available_cells(self):
        initial_available_cells = {}
        for floor_idx in range(self.number_of_floors):
            initial_available_cells[floor_idx] = []
        return initial_available_cells

    def init_core_cells(self,init_building_state):
        row_center_1 = math.floor(self.number_of_rows / 2) - 1
        row_center_2 = row_center_1 + 1
        column_center_1 = math.floor(self.number_of_columns / 2) - 1
        column_center_2 = column_center_1 + 1

        for floor in init_building_state:
            center_cell_1 = floor[row_center_1][column_center_1]
            center_cell_2 = floor[row_center_1][column_center_2]
            center_cell_3 = floor[row_center_2][column_center_1]
            center_cell_4 = floor[row_center_2][column_center_2]

            center_cell_1.update_cell_type(CORE_TYPE)
            center_cell_2.update_cell_type(CORE_TYPE)
            center_cell_3.update_cell_type(CORE_TYPE)
            center_cell_4.update_cell_type(CORE_TYPE)

            self.init_set_neigbors_availability(center_cell_1, init_building_state)
            self.init_set_neigbors_availability(center_cell_2, init_building_state)
            self.init_set_neigbors_availability(center_cell_3, init_building_state)
            self.init_set_neigbors_availability(center_cell_4, init_building_state)

        return init_building_state

    def init_set_neigbors_availability(self, cell, building_state):
        temp_available_neigbors = self.get_horizontal_neighbors(cell, building_state)
        for cell in temp_available_neigbors:
            if cell.type != CORE_TYPE:
                cell.set_availability_for_builtups(True)
                cell.set_availability_for_corridors(True)
                self.available_cells_for_builtups[cell.floor_idx].append(cell)
                self.available_cells_for_corridors[cell.floor_idx].append(cell)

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

                    if any(
                        neighbor.type == CORE_TYPE or neighbor.type == CORRIDOR_TYPE
                        for neighbor in neighbors
                    ):
                        cell.set_availability_for_corridors(True)
                        self.available_cells_for_corridors[floor_idx].append(cell)
                        cell.set_availability_for_builtups(True)
                        self.available_cells_for_builtups[floor_idx].append(cell)
                    else:
                        temp_is_available_for_builtups = False
                        for neighbor in neighbors:
                            if neighbor.type == BUILTUP_TYPE:
                                neighbor_housing_unit = self.get_housing_unit_by_id(neighbor.unit_id)
                                if (len(neighbor_housing_unit.cells) < self.MAX_NUMBER_OF_CELL_IN_HOUSING_UNIT):
                                    temp_is_available_for_builtups = True
                        if temp_is_available_for_builtups:
                            cell.set_availability_for_builtups(True)
                            self.available_cells_for_builtups[floor_idx].append(cell)

    def update_housing_units(self, current_cell):
        horizontal_neighbors = self.get_horizontal_neighbors(
            current_cell, self.building_state
        )
        current_floor_housing_units = [
            housing_unit
            for housing_unit in self.housing_units
            if housing_unit.floor == current_cell.floor_idx
        ]

        if len(current_floor_housing_units) == 0:
            self.create_new_housing_unit(current_cell, horizontal_neighbors)
        else:
            neighbor_housing_units = []
            horizontal_builtup_neighbors = [
                neighbor
                for neighbor in horizontal_neighbors
                if neighbor.type == BUILTUP_TYPE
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

            if len(neighbor_housing_units) == 0:
                self.create_new_housing_unit(current_cell, horizontal_neighbors)
            else:
                decided_housing_unit = self.decide_housing_unit_to_append(current_cell, neighbor_housing_units)
                if decided_housing_unit != None:
                    decided_housing_unit.append_cell(current_cell)
                else:
                    self.create_new_housing_unit(current_cell, horizontal_neighbors)

    def create_new_housing_unit(self, cell, horizontal_neighbors):
        horizontal_accessibility_neighbors = [
            neighbor
            for neighbor in horizontal_neighbors
            if neighbor.type == CORE_TYPE or CORRIDOR_TYPE
        ]
        if len(horizontal_accessibility_neighbors) >= 1:
            new_housing_unit = Housing_unit(cell.floor_idx)
            new_housing_unit.append_cell(cell)
            self.housing_units.append(new_housing_unit)
        else:
            raise ValueError(
                "The current cell can not define new housing unit due to the lack of accessibility to core or corridor!"
            )

    def get_housing_unit_by_id(self, id):
        return [housing_unit for housing_unit in self.housing_units if housing_unit.id == id][0]

    def is_all_neighbors_from_same_housing_unit(self, neighbor_cells):
        housing_unit_id = neighbor_cells[0].unit_id
        for cell in neighbor_cells:
            if cell.unit_id != housing_unit_id:
                return False
        return True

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
                    horizontal_empty_neighbors = [
                        neighbor
                        for neighbor in horizontal_neighbors
                        if neighbor.type == EMPTY_TYPE
                    ]
                    if len(horizontal_empty_neighbors) == 0:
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

                neighbor_housing_units_cuboid_rates.sort(
                    key=self.cuboid_rate_sort_key, reverse=True
                )
                return neighbor_housing_units_cuboid_rates[0]["housing_unit"]

    def cuboid_rate_sort_key(self, item):
        return item["cuboid_rate"]

    def calculate_housing_unit_cuboid_rate(self, housing_unit_cells):
        if len(housing_unit_cells) > 1:
            max_column_idx = 0
            max_row_idx = 0
            min_column_idx = math.inf
            min_row_idx = math.inf

            for cell in housing_unit_cells:
                if cell.column_idx > max_column_idx:
                    max_column_idx = cell.column_idx
                if cell.column_idx < min_column_idx:
                    min_column_idx = cell.column_idx
                if cell.row_idx > max_row_idx:
                    max_row_idx = cell.row_idx
                if cell.row_idx < min_row_idx:
                    min_row_idx = cell.row_idx
            bounding_width = abs(max_column_idx - min_column_idx) + 1
            bounding_height = abs(max_row_idx - min_row_idx) + 1
            area = bounding_width * bounding_height
            linearity = max(bounding_width, bounding_height)/min(bounding_width, bounding_height)
            number_of_cells = len(housing_unit_cells)

            fill_efficiency = number_of_cells / area
            linearity_penalty = 0
            if fill_efficiency == 1:
                # Linearity Penalty (uzun tek boyutlu yapılar için daha yüksek ceza)
                if bounding_width == 1 or bounding_height == 1:
                    if number_of_cells == 2:
                        linearity_penalty = 0.1  # 2 hücre için düşük ceza
                    elif number_of_cells == 3:
                        linearity_penalty = 0.4  # 3 hücre için daha yüksek ceza
                    else:
                        linearity_penalty = 0.6  # Daha uzun tek boyutlu yapılar için yüksek ceza

            compactness = fill_efficiency * (1 - linearity_penalty)

            if fill_efficiency == 1:
                cuboid_rate = compactness
            else:
            # # Final Cuboid Rate Hesaplama
                cuboid_rate = compactness

            # Cuboid rate'i sınırlamalar dahilinde tut
            cuboid_rate = max(0, min(cuboid_rate, 1))
        else :
            cuboid_rate, area, linearity = 0, 1 ,0

        return cuboid_rate, area, linearity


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

        floor_reward, terminated = self.evaluate_current_floor_housing_units(floor_idx)

        self.building_reward_by_floors[floor_idx] = {"reward_by_floor": floor_reward}

        score = sum(
            floor["reward_by_floor"]
            for floor in self.building_reward_by_floors.values()
        )

        score += len(self.housing_units)

        return score, terminated

    def evaluate_current_floor_housing_units(self, current_cell_floor_idx):
        terminated = False
        floor_reward = 0
        current_floor_housing_units = [
            housing_unit
            for housing_unit in self.housing_units
            if housing_unit.floor == current_cell_floor_idx
        ]

        for housing_unit in current_floor_housing_units:
            floor_reward += self.get_reward_for_unit(housing_unit)

            if len(housing_unit.cells) == 1:
                horizontal_neighbors = self.get_horizontal_neighbors(housing_unit.cells[0], self.building_state)
                horizontal_empty_neighbors = [
                    neighbor
                    for neighbor in horizontal_neighbors
                    if neighbor.type == EMPTY_TYPE
                ]
                if len(horizontal_empty_neighbors) == 0:
                    terminated = True

        return floor_reward, terminated

    def get_reward_for_unit(self, housing_unit):
        reward_by_unit = 0
        num_cells = len(housing_unit.cells)
        if num_cells > 1:
            # reward_by_unit += num_cells * 1
            reward_by_unit += self.calculate_housing_unit_cuboid_rate_2(housing_unit.cells)


            # _, area, linearity = self.calculate_housing_unit_cuboid_rate(housing_unit.cells)

            # # BONUS POINTS FOR PERFECT CUBOIDS
            # if area == num_cells and linearity <= 2:
            #     if num_cells == 2:
            #         reward_by_unit += num_cells * 0.2
            #     elif num_cells > 2 and num_cells <= 4:
            #         reward_by_unit += num_cells * 0.5
            #     elif num_cells > 4:
            #         reward_by_unit += num_cells * 1

        return reward_by_unit

    def get_horizontal_neighbors(self, cell, building_state):
        horizontal_neighbors = []
        floor_idx, row_idx, column_idx = cell.floor_idx, cell.row_idx, cell.column_idx

        if 0 <= row_idx + 1 < self.number_of_rows:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx + 1][column_idx]
            )

        if 0 <= row_idx - 1 < self.number_of_rows:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx - 1][column_idx]
            )

        if 0 <= column_idx + 1 < self.number_of_columns:
            horizontal_neighbors.append(
                building_state[floor_idx][row_idx][column_idx + 1]
            )

        if 0 <= column_idx - 1 < self.number_of_columns:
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
        Housing_unit.last_housing_unit_id = 0
        Cell.last_cell_id = 0
        self.housing_units = []
        self.available_cells_for_builtups = self.init_initial_available_cells()
        self.available_cells_for_corridors = self.init_initial_available_cells()
        self.building_state = self.make_init_building_state()
        self.building_reward_by_floors = {}

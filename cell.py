import random

EMPTY_TYPE = "empty"
CORE_TYPE = "core"
CORRIDOR_TYPE = "corridor"
BUILTUP_TYPE = "builtup"

CELL_TYPES = [EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE]

ACTION_SPACE_CELL_TYPES = [CORRIDOR_TYPE, BUILTUP_TYPE]


class Cell:
    last_cell_id = 0

    def __init__(self, type, floor_idx, row_idx, column_idx, unit_id=None):

        self.id = Cell.last_cell_id
        self.type = type
        self.floor_idx = floor_idx
        self.row_idx = row_idx
        self.column_idx = column_idx
        self.unit_id = unit_id
        self.is_available_for_builtups = False
        self.is_available_for_corridors = False

        Cell.last_cell_id += 1

    def __str__(self) -> str:
        return (
            f"Cell => type: {self.type} | floor_idx: {self.floor_idx} | row_idx: {self.row_idx} | "
            f"column_idx: {self.column_idx} | unit_id: {self.unit_id} | "
            f"is_available_for_builtups: {self.is_available_for_builtups} | "
            f"is_available_for_corridors: {self.is_available_for_corridors}"
        )

    def update_cell_type(self, new_type):
        self.type = new_type

    def set_availability_for_builtups(self, is_available):
        self.is_available_for_builtups = is_available

    def set_availability_for_corridors(self, is_available):
        self.is_available_for_corridors = is_available

    def randomize_cell_for_test(self):
        self.update_cell_type(random.choice(CELL_TYPES))

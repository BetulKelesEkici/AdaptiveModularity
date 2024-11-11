import random
from colors import colors

EMPTY_TYPE = "empty"
CORE_TYPE = "core"
CORRIDOR_TYPE = "corridor"
BUILTUP_TYPE = "builtup"

CELL_TYPES = [CORRIDOR_TYPE, BUILTUP_TYPE, EMPTY_TYPE, CORE_TYPE]

CELL_COLORS = {
    EMPTY_TYPE: "#E6E9E9",
    CORRIDOR_TYPE: "#B3C7C1",
    CORE_TYPE: "#F0A21B",
    BUILTUP_TYPE: "#FFF",
}

ACTION_SPACE_CELL_TYPES = [BUILTUP_TYPE, CORRIDOR_TYPE]


class Cell:
    cell_length = 3
    cell_width = 3
    cell_height = 3
    last_cell_id = 0

    def __init__(self, type, floor_idx, row_idx, column_idx, unit_id=None):

        self.id = Cell.last_cell_id
        self.type = type
        self.floor_idx = floor_idx
        self.row_idx = row_idx
        self.column_idx = column_idx
        self.unit_id = unit_id
        self.color = CELL_COLORS[type]
        self.is_available_for_builtups = False
        self.is_available_for_corridors = False
        self.geometry = [
            {
                "x": column_idx * self.cell_length,
                "y": row_idx * self.cell_width,
                "z": floor_idx * self.cell_height,
            },
            {
                "x": (column_idx + 1) * self.cell_length,
                "y": row_idx * self.cell_width,
                "z": floor_idx * self.cell_height,
            },
            {
                "x": (column_idx + 1) * self.cell_length,
                "y": (row_idx + 1) * self.cell_width,
                "z": floor_idx * self.cell_height,
            },
            {
                "x": column_idx * self.cell_length,
                "y": (row_idx + 1) * self.cell_width,
                "z": floor_idx * self.cell_height,
            },
        ]

        Cell.last_cell_id += 1

    def __str__(self) -> str:
        return (
            "Cell => type: "
            + self.type
            + " | floor_idx: "
            + str(self.floor_idx)
            + " | row_idx: "
            + str(self.row_idx)
            + " | column_idx: "
            + str(self.column_idx)
            + " | unit_id: "
            + str(self.unit_id)
            + " | is_available_for_builtups: "
            + str(self.is_available_for_builtups)
            + " | is_available_for_corridors: "
            + str(self.is_available_for_corridors)
        )

    def get_cell_visual(self):
        if self.type == EMPTY_TYPE:
            if self.is_available_for_corridors:
                return "[-]"
            elif self.is_available_for_builtups:
                return "[/]"
            else:
                return "[ ]"
        elif self.type == CORE_TYPE:
            return "[©]"
        elif self.type == CORRIDOR_TYPE:
            return "[¤]"
        elif self.type == BUILTUP_TYPE:
            if self.unit_id == None:
                return "[#]"
            else:
                color_index = self.unit_id % len(colors.bg.BG_COLORS)
                color = colors.bg.BG_COLORS[color_index]
                return color + "[" + str(self.unit_id)[-1] + "]" + colors.reset
        else:
            return "[!]"

    def update_cell_type(self, new_type):
        self.type = new_type
        self.color = CELL_COLORS[new_type]

    def set_availability_for_builtups(self, is_available):
        self.is_available_for_builtups = is_available

    def set_availability_for_corridors(self, is_available):
        self.is_available_for_corridors = is_available

    def randomize_cell_for_test(self):
        self.update_cell_type(random.choice(CELL_TYPES))

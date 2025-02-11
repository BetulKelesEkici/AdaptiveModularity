from cell import EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE, BUILTUP_TYPE, CELL_TYPES


class Housing_unit:

    last_housing_unit_id = 0

    def __init__(self, floor_idx):
        self.id = Housing_unit.last_housing_unit_id
        self.floor = floor_idx
        self.cells = []
        Housing_unit.last_housing_unit_id += 1

    def append_cell(self, cell):
        self.cells.append(cell)
        cell.unit_id = self.id

    def __str__(self) -> str:
        return (
            "HousingUnit => id: "
            + str(self.id)
            + " | floor: "
            + str(self.floor)
            + " | cells: "
            + str(self.cells)
        )

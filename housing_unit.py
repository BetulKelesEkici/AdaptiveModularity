class Housing_unit:

    last_housing_unit_id = 1

    def __init__(self, floor_idx):
        self.id = Housing_unit.last_housing_unit_id
        self.floor = floor_idx
        self.cells = []
        Housing_unit.last_housing_unit_id += 1

    def append_cell(self, cell):
        self.cells.append(cell)
        cell.unit_id = self.id

    def __str__(self) -> str:
        return f"HousingUnit => id: {self.id} | floor: {self.floor} | cells: {self.cells}"

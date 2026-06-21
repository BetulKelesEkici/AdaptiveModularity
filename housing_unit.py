class Housing_unit:

    def __init__(self, floor_idx, unit_id):
        # unit_id is assigned by the owning Building (a per-instance counter,
        # not a shared class-level counter), so multiple Buildings / envs living
        # in the same process never collide on housing-unit ids.
        self.id = unit_id
        self.floor = floor_idx
        self.cells = []

    def append_cell(self, cell):
        self.cells.append(cell)
        cell.unit_id = self.id

    def __str__(self) -> str:
        return f"HousingUnit => id: {self.id} | floor: {self.floor} | cells: {self.cells}"

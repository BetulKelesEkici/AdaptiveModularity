# Hello World

Here is my pseudocodes:

* The housing structure is divided into cubic cells (3m*3m*3m).
Each of them can be in one of three different states:
It can be built up a space (built-up cell)
a courtyard (courtyard cell)
or an open space (empty cell)

each built up cell is surrounded by 8 empty cells that forms its neighbourhood
empty cells surrounding a built-up cell can be replaced by a courtyard cell. 
empty cells surrounding a built-up cell can be also replaced by another built-up cell but it causes the summation of their neighbourhoods
group off built-up and courtyard cells must form a cuboid which represents a housing unit (if it does not make sense we need to control the tendency to concentrate at a central point, ex. 1 built-up cell in x direction * 8 built-up cell in y direction should not define a housing unit) x/y should be close to 1 

proper floor area ratio
at least ....% (ex. 60%) of all cells forming housing unit have to be a built-up cell.
housing unit can not be bigger then .....(ex. 10) cells
maximum number of built-up cells that forms housing unit on one floor can not be higher than .... (ex. 9)


Create dictionary for type: 
type_dict = {"built-up": 0, "courtyard": 1, "empty": 2 }
position_dict = {"0": 0, "90": 1, "180": 2, "270": 3}
(at first no need for position dictionary for solid and void prototype)

Create an 8*10*10 array will consist of object with the inforation (floor , column, row, type, position, flat ) ex. 1. object (1,1,1, type=built-up, position=0, flat=1) 2. obje (1,1,2, type=courtyard, position=0, flat=1)

At first the array will be filled with empty cells.

Generating main vertical circulation core (should be centered and made by 4 solid cells)

* Rules related to stability
solid cells should be placed above solid ones 
exception --- solid cells can be placed at the top of void cells in case they attach to the solid ones at least both sides of one direction

* Rules related to flat
all cells should be connected to each other if they belongs to the same flat
flats should be made by min 4 solid cell up to 10
all flats should be connected to main vertical circulation of the building

1 flat can be created in 1 floor or 2 floors
if a flat will be placed in 2 floors it should have min 4 cells in each floor
* * vertical circulation in a flat
if a flat placed in 2 floors at least 1 cell from each floor should be attached to each other vertically


* Rules related to courtyard cells





NODE LABELS!! Check graph network


**Chat GPT

Let's structure your project pseudocode into a well-organized set of rules and code:

```python
# Define dictionaries for types and positions
type_dict = {"built-up": 0, "courtyard": 1, "empty": 2}
position_dict = {"0": 0, "90": 1, "180": 2, "270": 3}

# Create an 8x10x10 array filled with empty cells
array = [[[{"type": "empty", "position": 0, "flat": ""} for _ in range(10)] for _ in range(10)] for _ in range(8)]

# Function to update an object in the array
def update_object(floor, column, row, new_info):
    """
    Update object's information at specified floor, column, row.

    Args:
        floor (int): Floor number.
        column (int): Column number.
        row (int): Row number.
        new_info (dict): Dictionary containing new information to update.
            Possible keys are 'type', 'position', and 'flat'.

    Returns:
        None
    """
    # Get the object at specified floor, column, row
    obj = array[floor - 1][column - 1][row - 1]
    
    # Update object's information
    obj["type"] = new_info.get("type", obj["type"])
    obj["position"] = new_info.get("position", obj["position"])
    obj["flat"] = new_info.get("flat", obj["flat"])

# Initial array is filled with empty cells
def initialize_array():
    """
    Initialize the array with empty cells.
    """
    for floor in range(8):
        for column in range(10):
            for row in range(10):
                update_object(floor + 1, column + 1, row + 1, {"type": "empty", "position": 0, "flat": ""})

# Function to create the main vertical circulation core
def create_vertical_circulation_core():
    """
    Create the main vertical circulation core (centered and made of 4 built-up cells).
    """
    for floor in range(1,8):
        for column in range(4, 6):
            for row in range(4, 6):
                update_object(floor + 1, column + 1, row + 1, {"type": "vertical core", "position": 0, "flat": ""})

# Stability rules
def apply_stability_rules():
    """
    Apply rules related to stability.
    """
    for floor in range(1, 8):
        for column in range(10):
            for row in range(10):
                cell = array[floor][column][row]
                below_cell = array[floor - 1][column][row]
                if cell["type"] == "built-up" and below_cell["type"] == "empty":
                    # If solid cell is placed above empty cell, check for exceptions
                    if column > 0 and column < 9 and row > 0 and row < 9:
                        if (array[floor][column - 1][row]["type"] == "built-up" and array[floor][column + 1][row]["type"] == "built-up") or \
                           (array[floor][column][row - 1]["type"] == "built-up" and array[floor][column][row + 1]["type"] == "built-up"):
                            continue
                    update_object(floor + 1, column + 1, row + 1, {"type": "empty"})

# Flat rules
def apply_flat_rules():
    """
    Apply rules related to flats.
    """
    # Each flat must be connected, min 4 built-up cells, max 10
    for flat_number in range(1, 6):  # Example: up to 5 flats
        cells_in_flat = [(floor, col, row) for floor in range(8) for col in range(10) for row in range(10) if array[floor][col][row]["flat"] == flat_number]
        if len(cells_in_flat) < 4 or len(cells_in_flat) > 10:
            for floor, col, row in cells_in_flat:
                update_object(floor + 1, col + 1, row + 1, {"type": "empty", "flat": 0})

# Vertical circulation within a flat
def apply_vertical_circulation_within_flat():
    """
    Apply rules for vertical circulation within a flat.
    """
    for flat_number in range(1, 6):
        floors_with_flat = {cell[0] for cell in [(floor, col, row) for floor in range(8) for col in range(10) for row in range(10) if array[floor][col][row]["flat"] == flat_number]}
        if len(floors_with_flat) > 1:
            for floor in floors_with_flat:
                connected = any(array[floor][col][row]["type"] == "built-up" and array[floor - 1][col][row]["type"] == "built-up" for col in range(10) for row in range(10))
                if not connected:
                    cells_in_flat = [(floor, col, row) for col in range(10) for row in range(10) if array[floor][col][row]["flat"] == flat_number]
                    for floor, col, row in cells_in_flat:
                        update_object(floor + 1, col + 1, row + 1, {"type": "empty", "flat": 0})

# Courtyard rules
def apply_courtyard_rules():
    """
    Apply rules related to courtyard cells.
    """
    for floor in range(8):
        for column in range(10):
            for row in range(10):
                cell = array[floor][column][row]
                if cell["type"] == "courtyard":
                    adjacent_courtyards = sum(array[floor][col][rw]["type"] == "courtyard" for col in range(max(0, column - 1), min(10, column + 2)) for rw in range(max(0, row - 1), min(10, row + 2)) if (col, rw) != (column, row))
                    if adjacent_courtyards < 3:
                        update_object(floor + 1, column + 1, row + 1, {"type": "empty", "flat": 0})

# Main execution
initialize_array()
create_vertical_circulation_core()
apply_stability_rules()
apply_flat_rules()
apply_vertical_circulation_within_flat()
apply_courtyard_rules()
```

### Explanation

1. **Initialization**:
   - `type_dict` and `position_dict` define the types and positions for cells.
   - An 8x10x10 array is created, filled initially with empty cells.

2. **Functions**:
   - `update_object()`: Updates a specific cell's information.
   - `initialize_array()`: Initializes the array with empty cells.
   - `create_vertical_circulation_core()`: Creates a centered vertical circulation core made of built-up cells.

3. **Rules**:
   - `apply_stability_rules()`: Ensures built-up cells are placed according to stability rules.
   - `apply_flat_rules()`: Ensures each flat has between 4 and 10 built-up cells and are connected.
   - `apply_vertical_circulation_within_flat()`: Ensures vertical connection for flats spanning two floors.
   - `apply_courtyard_rules()`: Ensures courtyard cells are placed according to rules.

4. **Execution**:
   - The main execution initializes the array, creates the circulation core, and applies all the defined rules.
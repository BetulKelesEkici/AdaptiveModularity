# Hello World

Here is my pseudocodes:

* First
* Second
* Third
* Forth
* fifth
* oki doki

Create dictionary for type: 
type_dict = {"void": 0, "solid": 1}
position_dict = {"0": 0, "90": 1, "180": 2, "270": 3}
(at first no need for position dictionary for solid and void)

Create an 10*10*10 array will consist of object with the inforation (floor , column, row, type, position, flat ) ex. 1. object (1,1,1, type=void, position=0, flat=1) 2. obje (1,1,2, type=void, position=0, flat=1)

At first the array will be filled with object with the type void or will be empty (null).

flats should be made by min 8 solid cell up to 12
1 flat can be created in 1 floor or 2 floors
if a flat will be placed in 2 floors it should have min 4 cells in each floor

all cells should be connected to each other if they belongs to the same flat
if a flat placed in 2 floors at least 1 cell from each floor should be attached to each other vertically

all flats should be connected to vertical circulation of the building


solid cells should be placed above solid ones 
solid cells can be placed at the top of void cells in case they attach to the solid ones at least both sides of one direction

NODE LABELS!! Check graph network

Generating main vertical circulation core (should be centered and made by 4 solid cells)


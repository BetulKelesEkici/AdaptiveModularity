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




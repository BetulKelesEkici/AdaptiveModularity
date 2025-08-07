def calculate_bounding_box(cells):
    min_column_idx = min(cell.column_idx for cell in cells)
    min_row_idx = min(cell.row_idx for cell in cells)
    max_column_idx = max(cell.column_idx for cell in cells)
    max_row_idx = max(cell.row_idx for cell in cells)
    return (min_column_idx, min_row_idx, max_column_idx, max_row_idx)

def place_shape_and_find_intersection(cells, shape):
    """
    Places a shape at each corner of the bounding box, both horizontally and vertically,
    and finds the intersection with cells.

    Args:
        cells: List of cell objects with column_idx and row_idx attributes
        shape: Tuple of (height, width) representing the shape to place

    Returns:
        Dictionary with corner positions as keys and lists of intersecting cells as values
    """
    if not cells:
        return {}

    # Create a map for quick cell lookup
    cell_map = {(cell.column_idx, cell.row_idx): cell for cell in cells}

    # Calculate the bounding box
    min_col, min_row, max_col, max_row = calculate_bounding_box(cells)

    # Define corner positions for horizontal orientation (original shape)
    horizontal_corners = {
        "top_left_horizontal": (min_col, min_row),
        "top_right_horizontal": (max_col - shape[1] + 1, min_row),
        "bottom_left_horizontal": (min_col, max_row - shape[0] + 1),
        "bottom_right_horizontal": (max_col - shape[1] + 1, max_row - shape[0] + 1)
    }

    # Check if shape is square - if so, skip vertical orientation
    is_square = shape[0] == shape[1]

    # Initialize intersections dictionary
    intersections = {}

    # Process horizontal orientation
    for corner_name, (start_col, start_row) in horizontal_corners.items():
        # Get cells that intersect with the shape placed at this corner
        intersecting_cells = []
        for r_offset in range(shape[0]):  # Iterate through shape height
            for c_offset in range(shape[1]):  # Iterate through shape width
                current_col = start_col + c_offset
                current_row = start_row + r_offset
                if (current_col, current_row) in cell_map:
                    intersecting_cells.append(cell_map[(current_col, current_row)])
        intersections[corner_name] = intersecting_cells

    # Only process vertical orientation if the shape is not square
    if not is_square:
        # Define corner positions for vertical orientation (swapped height and width)
        vertical_corners = {
            "top_left_vertical": (min_col, min_row),
            "top_right_vertical": (max_col - shape[0] + 1, min_row),
            "bottom_left_vertical": (min_col, max_row - shape[1] + 1),
            "bottom_right_vertical": (max_col - shape[0] + 1, max_row - shape[1] + 1)
        }

        # Process vertical orientation (swapped dimensions)
        for corner_name, (start_col, start_row) in vertical_corners.items():
            # Get cells that intersect with the shape placed at this corner
            intersecting_cells = []
            # For vertical orientation, iterate with swapped dimensions
            for r_offset in range(shape[1]):  # Iterate through shape height (swapped)
                for c_offset in range(shape[0]):  # Iterate through shape width (swapped)
                    current_col = start_col + c_offset
                    current_row = start_row + r_offset
                    if (current_col, current_row) in cell_map:
                        intersecting_cells.append(cell_map[(current_col, current_row)])
            intersections[corner_name] = intersecting_cells

    return intersections

def calculate_best_iou_placement(cells, shape):
    """
    Calculates the Intersection over Union (IoU) for each placement of the shape
    and returns the highest IoU value.

    IoU = (Area of Intersection) / (Area of Union)
        = (Number of intersecting cells) / (Shape area + Total cells - Intersecting cells)

    Args:
        cells: List of cell objects with column_idx and row_idx attributes
        shape: Tuple of (height, width) representing the shape to place

    Returns:
        float: The highest IoU value found
    """
    if not cells:
        return 0.0

    # Get all intersections for possible placements
    intersections = place_shape_and_find_intersection(cells, shape)

    # Calculate IoU for each placement
    iou_scores = []
    shape_area = shape[0] * shape[1]
    num_cells = len(cells)

    for placement, intersecting_cells in intersections.items():
        # Calculate areas
        intersection_area = len(intersecting_cells)
        union_area = shape_area + num_cells - intersection_area

        # Calculate IoU
        if union_area > 0:
            iou = intersection_area / union_area
        else:
            iou = 0

        iou_scores.append(iou)

    # Find the highest IoU
    return max(iou_scores) if iou_scores else 0.0

# # Sample code to test the function
# class Cell:
#     def __init__(self, column_idx, row_idx):
#         self.column_idx = column_idx
#         self.row_idx = row_idx

#     def __repr__(self):
#         return f"Cell({self.column_idx}, {self.row_idx})"

# def visualize_intersections(cells, shape, intersections):
#     """
#     Creates a visual representation of the cells and where the shape intersects.

#     Args:
#         cells: List of cell objects
#         shape: Tuple of (height, width)
#         intersections: Dictionary of intersections by corner
#     """
#     # Get the bounding box
#     min_col, min_row, max_col, max_row = calculate_bounding_box(cells)

#     # Create a dictionary to map each corner to a symbol
#     corner_symbols = {
#         "top_left_horizontal": "H",
#         "top_right_horizontal": "TRH",
#         "bottom_left_horizontal": "BLH",
#         "bottom_right_horizontal": "BRH",
#         "top_left_vertical": "V",
#         "top_right_vertical": "TRV",
#         "bottom_left_vertical": "BLV",
#         "bottom_right_vertical": "BRV"
#     }

#     # Create a grid representation
#     grid = []
#     for row in range(min_row - 1, max_row + 2):
#         grid_row = []
#         for col in range(min_col - 1, max_col + 2):
#             # Start with empty cell
#             cell_repr = "·"

#             # Mark if this is a cell in our original set
#             for cell in cells:
#                 if cell.column_idx == col and cell.row_idx == row:
#                     cell_repr = "C"

#             # Check intersections for each corner
#             for corner, corner_cells in intersections.items():
#                 for cell in corner_cells:
#                     if cell.column_idx == col and cell.row_idx == row:
#                         # If this cell intersects, mark it with the corner symbol
#                         # Use only the first character of the corner symbol for better visualization
#                         # orientation = "H" if "horizontal" in corner else "V"
#                         # position = corner.split("_")[0][0] + corner.split("_")[1][0]  # First chars of position words
#                         cell_repr = "X"

#             grid_row.append(cell_repr)
#         grid.append(grid_row)

#     # Print the grid
#     print("\nGrid visualization:")
#     print("C = Cell")
#     print("X = Intersection with shape")
#     print("· = Empty space")
#     print()

#     # Print column headers
#     print("   ", end="")
#     for col in range(min_col - 1, max_col + 2):
#         print(f"{col:<3}", end="")
#     print()

#     # Print the grid with row headers
#     for row_idx, row in enumerate(grid):
#         print(f"{min_row - 1 + row_idx:<2} ", end="")
#         print(" ".join(grid_row.ljust(2) for grid_row in row))

#     # Print shape dimensions for reference
#     print(f"\nShape dimensions: {shape[0]} rows × {shape[1]} columns")
#     if shape[0] != shape[1]:
#         print(f"Vertical orientation: {shape[1]} rows × {shape[0]} columns (swapped)")
#     else:
#         print("Shape is square - horizontal and vertical orientations are identical")

# def test_with_sample_cells():
#     cells = [
#         Cell(1, 1),
#         Cell(1, 2),
#         Cell(1, 3),
#         Cell(1, 4),
#         Cell(1, 5),
#         Cell(1, 6),
#         Cell(1, 7),
#         Cell(2, 1),
#         Cell(2, 2),
#         Cell(2, 3),
#         Cell(2, 4),
#         Cell(2, 5),
#         Cell(2, 6),
#         Cell(2, 7),
#         Cell(3, 1),
#         Cell(3, 2),
#         Cell(3, 3),
#         Cell(3, 4),
#         Cell(3, 5),
#         Cell(3, 6),
#         Cell(3, 7),
#         Cell(4, 1),
#         Cell(4, 2),
#         Cell(4, 3),
#         Cell(4, 4),
#         Cell(4, 5),
#         Cell(4, 6),
#         Cell(4, 7),
#         Cell(5, 1),
#         Cell(5, 2),
#         Cell(5, 3),
#         Cell(5, 4),
#         Cell(5, 5),
#         Cell(5, 6),
#         Cell(5, 7),
#         Cell(6, 1),
#         Cell(6, 2),
#         Cell(6, 3),
#         Cell(6, 4),
#         Cell(6, 5),
#         Cell(6, 6),
#         Cell(6, 7),
#         Cell(7, 1),
#         Cell(7, 2),
#         Cell(7, 3),
#         Cell(7, 4),
#         Cell(7, 5),
#         Cell(7, 6),
#         Cell(7, 7),
#     ]

#     # Shape with height=3, width=2
#     shape = (3, 2)

#     # Get intersections
#     intersections = place_shape_and_find_intersection(cells, shape)

#     print(f"Bounding box: {calculate_bounding_box(cells)}")
#     print(f"Shape to place: {shape} (height, width)")

#     # Print results
#     for corner, intersecting_cells in intersections.items():
#         print(f"\n{corner} corner has {len(intersecting_cells)} intersecting cells:")
#         for cell in intersecting_cells:
#             print(f"  - Cell at position ({cell.column_idx}, {cell.row_idx})")

#     # Visualize the results
#     visualize_intersections(cells, shape, intersections)

#     # Calculate the best IoU placement
#     best_iou = calculate_best_iou_placement(cells, shape)

#     print("\n--- Best Placement by IoU ---")
#     print(f"Best IoU value: {best_iou:.4f}")

# test_with_sample_cells()

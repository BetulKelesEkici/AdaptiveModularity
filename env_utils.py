import numpy as np 
import random
import string

def generate_unique_id(length=7, existing_ids=None):
    """
    Generates a unique alphanumeric ID of the specified length.

    Args:
        length: The desired length of the ID (default 7).
        existing_ids: A set of existing IDs to avoid duplicates (default None).

    Returns:
        A unique alphanumeric ID as a string.
    """
    characters = string.ascii_letters + string.digits  # All letters and digits
    existing_ids = existing_ids or set()  # Create an empty set if none provided

    while True:
        new_id = ''.join(random.choices(characters, k=length))
        if new_id not in existing_ids:
            existing_ids.add(new_id)  # Store the generated ID to avoid future duplicates
            return new_id
        
def plt2arr(fig):
    fig.canvas.draw()
    # grab the pixel buffer and dump it into a numpy array
    rgb_array = np.array(fig.canvas.renderer._renderer)
    return rgb_array

def remap(num, inMin, inMax, outMin, outMax):
    return outMin + (float(num - inMin) / float(inMax - inMin) * (outMax- outMin))
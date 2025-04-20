import numpy as np

def plt2arr(fig):
    fig.canvas.draw()
    # grab the pixel buffer and dump it into a numpy array
    rgb_array = np.array(fig.canvas.renderer._renderer)
    return rgb_array

def remap(num, inMin, inMax, outMin, outMax):
    return outMin + (float(num - inMin) / float(inMax - inMin) * (outMax- outMin))

def has_non_empty_list(dict):
    # Check if any list in the dictionary contains items
    return any(len(items) > 0 for items in dict.values())
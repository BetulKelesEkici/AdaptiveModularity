import numpy as np
import os
import datetime

def plt2arr(fig):
    fig.canvas.draw()
    # grab the pixel buffer and dump it into a numpy array
    rgb_array = np.array(fig.canvas.renderer._renderer)
    return rgb_array

def remap(num, inMin, inMax, outMin, outMax):
    return outMin + (float(num - inMin) / float(inMax - inMin) * (outMax- outMin))

def has_non_empty_list(dictionary_of_lists):
    # Check if any list in the dictionary contains items
    return any(items for items in dictionary_of_lists.values())

def get_experiment_path(experiments_dir = "./logs"):
    experiments = [d for d in os.listdir(experiments_dir)]

    if not experiments:
        print("No experiments found in the '" + experiments_dir + "' directory.")
        exit(1)

    # Create list of tuples (experiment_name, creation_time, full_path)
    experiments_with_time = []
    for experiment in experiments:
        experiment_path = os.path.join(experiments_dir, experiment)
        if '[SEMI_RANDOM]' in experiment and '[TUNING]' not in experiment:
            if os.path.isdir(experiment_path):
                creation_time = os.path.getctime(experiment_path)
                experiments_with_time.append((experiment, creation_time, experiment_path))

    # Sort by creation time (oldest first, newest last)
    experiments_with_time.sort(key=lambda x: x[1])

    print("Available experiments (sorted by creation date):")
    for i, (experiment, creation_time, _) in enumerate(experiments_with_time):
        print(f"{i+1}. {experiment}")

    # Let user choose which experiment to evaluate
    while True:
        try:
            choice = int(input("\nEnter the number of the experiment to evaluate (or 0 to exit): "))
            if choice == 0:
                exit(0)
            if 1 <= choice <= len(experiments_with_time):
                break
            print("Invalid choice. Please try again.")
        except ValueError:
            print("Please enter a valid number.")

    experiment_path = experiments_with_time[choice-1][2]  # Get the full path
    return experiment_path
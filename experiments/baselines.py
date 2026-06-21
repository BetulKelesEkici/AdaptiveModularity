"""Non-learning baselines: random agent and a greedy heuristic.

Both operate on the flat-Discrete env so they share the action space and
metrics with the trained agents (apples-to-apples comparison the reviewer asked
for: "comparison against a random agent / greedy heuristic").
"""

import numpy as np

from cell import ACTION_SPACE_CELL_TYPES, BUILTUP_TYPE


def random_policy(obs, env):
    """Uniformly random action over the whole (mostly-invalid) action space."""
    return env.action_space.sample()


def make_greedy_policy():
    """Greedy heuristic: among *valid* placements, prefer built-up cells and
    pick a random position; fall back to a valid hall placement otherwise.
    Maximizes occupancy while always staying within the CA constraints."""
    bid = ACTION_SPACE_CELL_TYPES.index(BUILTUP_TYPE)
    n_types = len(ACTION_SPACE_CELL_TYPES)

    def predict(obs, env):
        mask = env.action_masks()
        valid = np.flatnonzero(mask)
        if len(valid) == 0:  # should not happen (mask falls back to all-True)
            return int(env.action_space.sample())
        builtups = valid[valid % n_types == bid]
        pool = builtups if len(builtups) else valid
        return int(np.random.choice(pool))

    return predict

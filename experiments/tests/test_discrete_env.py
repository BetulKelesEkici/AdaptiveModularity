"""Sanity tests for the flat-Discrete env, action masking, and seeding."""

import random

import numpy as np

from experiments.discrete_env import BuildingMassingDiscreteEnv
from experiments.baselines import make_greedy_policy
from experiments.metrics import building_metrics
from cell import ACTION_SPACE_CELL_TYPES, EMPTY_TYPE, CORE_TYPE, CORRIDOR_TYPE


def make_disc(random_core=False):
    return BuildingMassingDiscreteEnv(
        dict(NUM_OF_FLOORS=1, NUM_OF_ROWS=10, NUM_OF_COLUMNS=10, MAX_STEPS=400,
             RANDOM_CORE=random_core)
    )


def test_decode_encode_bijection():
    env = make_disc()
    assert env.N_ACTIONS == 1 * 10 * 10 * 2
    for i in range(env.N_ACTIONS):
        f, r, c, t = env.decode(i)
        assert 0 <= f < 1 and 0 <= r < 10 and 0 <= c < 10 and 0 <= t < 2
        assert env.encode(f, r, c, t) == i


def test_action_masks_only_mark_valid_placements():
    env = make_disc()
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask.dtype == bool and mask.shape == (env.N_ACTIONS,)
    assert mask.any()  # fresh building always has placeable neighbors around the core
    for a in np.flatnonzero(mask):
        f, r, c, t = env.decode(a)
        cell = env.building.building_state[f][r][c]
        assert cell.type == EMPTY_TYPE
        if ACTION_SPACE_CELL_TYPES[t] == CORRIDOR_TYPE:
            assert cell.is_available_for_corridors
        else:
            assert cell.is_available_for_builtups


def _non_empty(env):
    return sum(
        1
        for fl in env.building.building_state
        for row in fl
        for cell in row
        if cell.type != EMPTY_TYPE
    )


def test_masking_never_produces_invalid_action():
    """The core masking invariant: when the agent only picks masked-valid
    actions, no step is ever an invalid placement (a non-terminal step that
    leaves the building unchanged). Filling completeness is NOT asserted (a
    greedy built-up-only policy legitimately stalls early)."""
    env = make_disc()
    obs, _ = env.reset(seed=0)
    greedy = make_greedy_policy()
    terminated = truncated = False
    invalid = 0
    placements = 0
    while not (terminated or truncated):
        a = greedy(obs, env)
        assert env.action_masks()[a], "greedy picked a masked-out action"
        before = _non_empty(env)
        obs, r, terminated, truncated, _ = env.step(a)
        after = _non_empty(env)
        if after > before:
            placements += 1
        elif not (terminated or truncated):
            invalid += 1  # non-terminal step that placed nothing == invalid
    assert invalid == 0, f"masking must yield zero invalid actions, got {invalid}"
    assert placements > 0


def test_reset_with_random_core_is_reproducible():
    def core_cells(env):
        return sorted(
            (r, c)
            for r in range(env.NUM_OF_ROWS)
            for c in range(env.NUM_OF_COLUMNS)
            if env.building.building_state[0][r][c].type == CORE_TYPE
        )

    random.seed(123)
    e1 = make_disc(random_core=True)
    e1.reset()
    c1 = core_cells(e1)

    random.seed(123)
    e2 = make_disc(random_core=True)
    e2.reset()
    c2 = core_cells(e2)

    assert len(c1) == 4  # 2x2 core
    assert c1 == c2, f"random core not reproducible under same global seed: {c1} vs {c2}"


def test_multiple_envs_in_one_process_do_not_corrupt_units():
    """Regression: several Building/env instances in ONE process (DummyVecEnv,
    or a train+eval pair) must NOT corrupt each other's housing-unit bookkeeping.
    Invariant: every built-up cell's unit_id keys a unit that contains the cell."""
    from cell import BUILTUP_TYPE
    greedy = make_greedy_policy()

    def violations(env):
        b = env.building
        v = 0
        for fl in b.building_state:
            for row in fl:
                for cell in row:
                    if cell.type == BUILTUP_TYPE:
                        u = cell.unit_id
                        if u not in b.housing_units or cell not in b.housing_units[u].cells:
                            v += 1
        return v

    envs = [
        BuildingMassingDiscreteEnv(
            dict(NUM_OF_FLOORS=1, NUM_OF_ROWS=10, NUM_OF_COLUMNS=10, MAX_STEPS=80)
        )
        for _ in range(4)
    ]
    for e in envs:
        e.reset()
    total = 0
    for _ in range(1000):
        for e in envs:
            a = greedy(None, e)
            _, _, term, trunc, _ = e.step(a)
            if term or trunc:
                total += violations(e)
                e.reset()
    assert total == 0, f"shared-id corruption across envs in one process: {total} violations"


def test_fixed_core_default_unchanged():
    """The default (fixed) core stays at the documented central 2x2."""
    env = make_disc(random_core=False)
    env.reset(seed=0)
    cores = [
        (r, c)
        for r in range(env.NUM_OF_ROWS)
        for c in range(env.NUM_OF_COLUMNS)
        if env.building.building_state[0][r][c].type == CORE_TYPE
    ]
    assert sorted(cores) == [(4, 4), (4, 5), (5, 4), (5, 5)]

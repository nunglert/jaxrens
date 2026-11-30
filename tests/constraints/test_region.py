"""Tests for the sampling-region constraint and ``with_environment``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxrens.constraints.base import make_move_gate, with_environment
from jaxrens.constraints.min_distance import min_distance_descriptor
from jaxrens.constraints.region import region_descriptor

CELL = jnp.diag(jnp.array([4.0, 4.0, 10.0]))
NORMAL = (0.0, 0.0, 1.0)


def _region():
    d = region_descriptor(NORMAL, 10.0, 2.0, 5.0)
    return d, d.build(**d.build_kwargs)


def test_region_predicate():
    desc, pred = _region()
    assert desc.depends_on == frozenset({"positions"})
    assert not desc.sees_environment
    types = jnp.zeros(2, jnp.int32)
    inside = jnp.array([[1.0, 1.0, 2.5], [3.0, 3.0, 4.9]])
    assert bool(pred(inside, types, CELL))
    above = inside.at[1, 2].set(5.1)
    assert not bool(pred(above, types, CELL))
    below = inside.at[0, 2].set(1.9)
    assert not bool(pred(below, types, CELL))
    # Wrapped through the top of the cell: lands at 0.5, below the floor.
    wrapped = inside.at[0, 2].set(10.5)
    assert not bool(pred(wrapped, types, CELL))


def test_region_does_not_gate_type_moves():
    desc, _ = _region()
    assert make_move_gate((desc,), frozenset({"types"})) is None


def test_with_environment_sees_fixed_atoms():
    md = min_distance_descriptor(np.full((1, 1), 1.0), type_dependent=False)
    assert md.sees_environment
    fixed = np.array([[0.0, 0.0, 0.0]])
    env = with_environment(md, fixed, np.zeros(1, np.int32))
    assert not env.sees_environment
    assert env.depends_on == md.depends_on
    pred = env.build(**env.build_kwargs)
    types = jnp.zeros(1, jnp.int32)
    # A lone mobile atom: nothing to violate without the environment...
    plain = md.build(**md.build_kwargs)
    close = jnp.array([[0.5, 0.0, 0.0]])
    assert bool(plain(close, types, CELL))
    # ...but it overlaps the fixed atom once the environment is in.
    assert not bool(pred(close, types, CELL))
    assert bool(pred(jnp.array([[2.0, 0.0, 0.0]]), types, CELL))


def test_with_environment_leaves_per_atom_constraints_alone():
    desc, _ = _region()
    assert with_environment(desc, np.zeros((1, 3)), np.zeros(1)) is desc

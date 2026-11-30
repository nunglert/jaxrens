"""Tests for :class:`jaxrens.backends.frozen.FrozenEnvironment`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.backends.base import eval_energy_and_forces
from jaxrens.backends.frozen import FrozenEnvironment
from jaxrens.backends.hamiltonian import Hamiltonian, unwrap_model
from jaxrens.backends.lj import create_lj
from jaxrens.backends.softcore import SoftCoreTerm
from jaxrens.cli.run import _has_softcore

CELL = jnp.diag(jnp.array([3.4, 3.4, 12.0]))
FIXED = jnp.array(
    [[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [0.0, 1.7, 0.0], [1.7, 1.7, 0.0]]
)
MOBILE = jnp.array([[0.85, 0.85, 1.1], [2.55, 0.85, 1.3]])


@pytest.fixture
def lj():
    return create_lj(
        epsilon=1.0, sigma=1.0, cutoff=2.5, supercell_trafo=(2, 2, 1)
    )


def _full(fixed, mobile):
    return jnp.concatenate([fixed, mobile])


def test_energy_is_full_energy_minus_reference(lj):
    types_f = jnp.zeros(4, jnp.int32)
    types_m = jnp.zeros(2, jnp.int32)
    e_full = lj(_full(FIXED, MOBILE), jnp.zeros(6, jnp.int32), CELL, 0).energy
    frozen = FrozenEnvironment(lj, FIXED, types_f, e_ref=-3.0)
    e = frozen(MOBILE, types_m, CELL, 0).energy
    assert float(e) == pytest.approx(float(e_full) + 3.0, rel=1e-6)


def test_forces_are_the_mobile_rows_of_the_full_forces(lj):
    types_m = jnp.zeros(2, jnp.int32)
    full = eval_energy_and_forces(
        lj, _full(FIXED, MOBILE), jnp.zeros(6, jnp.int32), CELL, 0
    )
    frozen = FrozenEnvironment(lj, FIXED, jnp.zeros(4, jnp.int32))
    res = eval_energy_and_forces(frozen, MOBILE, types_m, CELL, 0)
    assert res.forces.shape == (2, 3)
    np.testing.assert_allclose(
        res.forces, full.forces[4:], rtol=1e-5, atol=1e-5
    )


def test_capabilities_mirror_the_model(lj):
    frozen = FrozenEnvironment(lj, FIXED, jnp.zeros(4, jnp.int32))
    # LJ has no neighbour list and no z-table, so the wrapper must not
    # pretend otherwise: the runtime probes these with ``hasattr``.
    assert not hasattr(frozen, "max_neighbors_for")
    assert not hasattr(frozen, "atomic_numbers")

    class WithNeighbors:
        r_cutoff = 2.0
        atomic_numbers = (1, 8)

        def __call__(self, *a, **k):  # pragma: no cover - not evaluated
            raise AssertionError

        def max_neighbors_for(self, positions, cell):
            return positions.shape[0]

    frozen = FrozenEnvironment(WithNeighbors(), FIXED, jnp.zeros(4, jnp.int32))
    assert frozen.atomic_numbers == (1, 8)
    # Neighbour counts are taken over the full system.
    assert frozen.max_neighbors_for(MOBILE, CELL) == 6


def test_outer_hamiltonian_treats_it_as_the_model(lj):
    inner = Hamiltonian(lj, [SoftCoreTerm()])
    frozen = FrozenEnvironment(inner, FIXED, jnp.zeros(4, jnp.int32))
    outer = Hamiltonian(frozen)
    assert unwrap_model(outer) is frozen
    # The soft core inside the wrapper is found, so the runtime does not
    # add a second one outside it.
    assert _has_softcore(outer)
    assert not _has_softcore(
        Hamiltonian(FrozenEnvironment(lj, FIXED, jnp.zeros(4, jnp.int32)))
    )


def test_nesting_is_rejected(lj):
    frozen = FrozenEnvironment(lj, FIXED, jnp.zeros(4, jnp.int32))
    with pytest.raises(TypeError):
        FrozenEnvironment(frozen, FIXED, jnp.zeros(4, jnp.int32))

"""Tests for the slab jump moves in :mod:`jaxrens.sampling.moves.surface`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.backends.base import BackendResult
from jaxrens.backends.lj import create_lj
from jaxrens.sampling.moves import surface
from jaxrens.state.mc_state import MCState

L = 1.0  # surface lattice constant
CELL = jnp.diag(jnp.array([4 * L, 4 * L, 10.0]))
NORMAL = (0.0, 0.0, 1.0)
Z_LO, Z_HI = 2.0, 6.0
LAYER = 0.7
OFFSET = (0.5, 0.5)


class Flat:
    """Zero energy everywhere: every in-bounds proposal is accepted."""

    r_cutoff = None

    def __call__(
        self, positions, types, cell, max_neighbors, ensemble_params=None
    ):
        return BackendResult(energy=jnp.zeros((), positions.dtype))


def _state(positions, types, energy=0.0):
    return MCState(
        positions=jnp.asarray(positions, jnp.float32),
        types=jnp.asarray(types, jnp.int32),
        energy=jnp.asarray(energy, jnp.float32),
        cell=CELL,
        step_size=jnp.asarray(0.1),
        step_sizes=jnp.array([0.1]),
        n_accepted=jnp.zeros(1, dtype=jnp.int32),
        n_proposed=jnp.zeros(1, dtype=jnp.int32),
        max_neighbor_count=jnp.asarray(0, dtype=jnp.int32),
        overflow=jnp.asarray(False),
        ensemble_params={},
    )


POS = np.array([[0.5, 0.5, 3.0], [1.5, 2.5, 3.5], [2.5, 1.5, 4.0]])
TYPES = np.array([0, 1, 1])


def _run(step, n=400, emax=1.0, state=None):
    state = state if state is not None else _state(POS, TYPES)
    keys = jax.random.split(jax.random.key(0), n)
    new, info = jax.vmap(lambda k: step(k, state, emax))(keys)
    return np.asarray(new.positions), np.asarray(info.accepted), state


def _moved_atoms(new_pos):
    return np.any(np.abs(new_pos - POS[None]) > 1e-6, axis=-1)


def _in_plane_residual(d):
    """In-plane displacement modulo the cell, in lattice units, as (n, 2)."""
    frac = d[..., :2] / np.asarray(CELL)[[0, 1], [0, 1]]
    frac = frac - np.round(frac)
    return frac * 4  # cell is 4x4 lattice constants


def _lattice_kernel(**kw):
    return surface.build_lattice_site_kernel(
        Flat(), (L, 0.0, 0.0), (0.0, L, 0.0), **kw
    )


def _hop_kernel(**kw):
    return surface.build_layer_hop_kernel(
        Flat(), (L, 0.0, 0.0), (0.0, L, 0.0), NORMAL, LAYER, OFFSET, **kw
    )


def test_jump_tables_are_closed_under_negation():
    for skip_zero in (True, False):
        t = surface._jump_table((L, 0, 0), (0.3, L, 0), 2, skip_zero=skip_zero)
        rows = {tuple(np.round(v, 5)) for v in t}
        assert rows == {tuple(np.round(-v, 5) + 0.0) for v in t}
        assert ((0.0, 0.0, 0.0) in rows) is (not skip_zero)


def test_lattice_site_moves_one_atom_by_a_lattice_vector():
    new, acc, _ = _run(_lattice_kernel(max_jump=1))
    assert acc.all()
    moved = _moved_atoms(new)
    assert (moved.sum(axis=1) == 1).all()
    d = (new - POS[None])[moved]
    np.testing.assert_allclose(d[:, 2], 0.0, atol=1e-6)
    res = _in_plane_residual(d)
    np.testing.assert_allclose(res, np.round(res), atol=1e-5)
    assert (np.abs(np.round(res)) <= 1).all()
    # Wrapped back into the cell in-plane.
    assert new[..., :2].min() >= 0.0 and new[..., :2].max() < 4 * L


def test_layer_hop_changes_layer_with_registry_offset():
    new, acc, _ = _run(_hop_kernel(max_jump=0))
    assert acc.all()
    moved = _moved_atoms(new)
    assert (moved.sum(axis=1) == 1).all()
    d = (new - POS[None])[moved]
    np.testing.assert_allclose(np.abs(d[:, 2]), LAYER, atol=1e-5)
    # Up and down both occur, and the in-plane part is the registry offset.
    assert (d[:, 2] > 0).any() and (d[:, 2] < 0).any()
    res = _in_plane_residual(d) - np.asarray(OFFSET)
    np.testing.assert_allclose(res, np.round(res), atol=1e-5)


def test_reinsert_lands_in_the_region():
    step = surface.build_reinsert_kernel(
        Flat(),
        tuple(float(x) for x in CELL[0]),
        tuple(float(x) for x in CELL[1]),
        NORMAL,
        Z_LO,
        Z_HI,
    )
    new, acc, _ = _run(step)
    assert acc.all()
    moved = _moved_atoms(new)
    r = new[moved]
    assert (r[:, 2] >= Z_LO).all() and (r[:, 2] <= Z_HI).all()


@pytest.mark.parametrize(
    "make", [_lattice_kernel, _hop_kernel], ids=["lattice_site", "layer_hop"]
)
def test_species_scope_only_moves_that_species(make):
    new, _, _ = _run(make(species=(0,)))
    moved = _moved_atoms(new)
    assert moved[:, 0].all() and not moved[:, 1:].any()


def test_no_eligible_atom_rejects():
    new, acc, _ = _run(_lattice_kernel(species=(7,)), n=20)
    assert not acc.any()
    np.testing.assert_allclose(new, np.broadcast_to(POS, new.shape))


def test_energy_ceiling_rejects_and_restores():
    new, acc, _ = _run(_lattice_kernel(), n=20, emax=-1.0)
    assert not acc.any()
    np.testing.assert_allclose(new, np.broadcast_to(POS, new.shape), atol=1e-6)


def test_in_plane_wrap_leaves_the_energy_unchanged():
    lj = create_lj(
        epsilon=1.0, sigma=1.0, cutoff=2.5, supercell_trafo=(2, 2, 1)
    )
    pos = jnp.asarray(POS, jnp.float32)
    shifted = pos.at[1].add(jnp.array([4 * L + 0.3, -4 * L, 0.0]))
    wrapped = pos.at[1].set(surface._wrap_in_plane(shifted[1], CELL))
    types = jnp.zeros(3, jnp.int32)
    e1 = float(lj(shifted, types, CELL, 0).energy)
    e2 = float(lj(wrapped, types, CELL, 0).energy)
    assert e1 == pytest.approx(e2, rel=1e-5)
    np.testing.assert_allclose(wrapped[1, 2], shifted[1, 2])


def test_bad_max_jump_is_rejected():
    with pytest.raises(ValueError):
        _lattice_kernel(max_jump=0)
    with pytest.raises(ValueError):
        _hop_kernel(max_jump=-1)


# ---------------------------------------------------------------------------
# GMC with reflecting walls
# ---------------------------------------------------------------------------


def _gmc_wall_chain(n_walkers=3000, n_steps=25, step_size=0.6):
    """Uniform samples in the region, pushed through GMC + region gate."""
    from jaxrens.constraints.region import region_descriptor
    from jaxrens.sampling.move_kernel import MoveKernel
    from jaxrens.sampling.moves import galilean
    from jaxrens.sampling.mwg import build_mwg
    from jaxrens.surface import uniform_in_region

    wall = (NORMAL, 10.0, Z_LO, Z_HI)
    desc = MoveKernel(
        name="gmc",
        build_kernel=galilean.build_kernel,
        kernel_kwargs={"n_reflect": 5, "wall": wall},
        step_size=step_size,
        extra_state_fields={
            "direction": (
                jnp.ndarray,
                lambda p, t, cell=None: jnp.zeros_like(p),
            )
        },
        mutates=frozenset({"positions"}),
    )
    init_fn, _, (move,) = build_mwg(
        Flat(), [desc], (region_descriptor(*wall),)
    )
    keys = jax.random.split(jax.random.key(1), n_walkers)
    pos = jax.vmap(
        lambda k: uniform_in_region(k, 1, CELL[0], CELL[1], NORMAL, Z_LO, Z_HI)
    )(keys)

    def chain(p, key):
        st = init_fn(
            p, jnp.zeros(1, jnp.int32), 0.0, CELL, jnp.array([step_size])
        )

        def body(s, k):
            s, info = move(s, k, 1.0)
            return s, info.accepted

        st, acc = jax.lax.scan(body, st, jax.random.split(key, n_steps))
        return st.positions[0, 2], acc.mean()

    z, acc = jax.vmap(chain)(
        pos, jax.random.split(jax.random.key(2), n_walkers)
    )
    return np.asarray(z), float(np.mean(acc))


def test_gmc_wall_reflection_keeps_the_uniform_distribution():
    """Detailed balance check: the uniform target must stay invariant.

    The energy is flat, so every trajectory that ends inside the region
    should be accepted and the wall alone shapes the dynamics.  Starting
    from exact uniform samples, the height histogram after many GMC moves
    must still be flat; a biased reflection rule piles walkers up near or
    away from the walls.
    """
    z, acc = _gmc_wall_chain()
    assert (z >= Z_LO - 1e-5).all() and (z <= Z_HI + 1e-5).all()
    assert acc > 0.5  # the wall turns trajectories back instead of losing them
    counts, _ = np.histogram(z, bins=8, range=(Z_LO, Z_HI))
    expected = len(z) / 8
    # Poisson noise per bin ~ sqrt(375) ~ 19; allow 5 sigma.
    assert np.abs(counts - expected).max() < 5 * np.sqrt(expected), counts

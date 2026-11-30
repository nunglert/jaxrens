"""Single-atom jump moves for slab nested sampling (Riccius et al. 2026).

GMC alone does not decorrelate adsorbates on a crystalline surface well: an
atom sitting in a hollow site is separated from the equivalent neighbouring
sites by a barrier, so walkers stay confined to the site pattern they were
cloned from.  These moves connect such regions in one step:

- build_reinsert_kernel: move one atom to a uniform random point of the
  sampling region ("random displacement" in Riccius et al.)
- build_lattice_site_kernel: translate one atom by a surface lattice vector
  ``i a + j b`` ("lattice site step")
- build_layer_hop_kernel: translate one atom to a site of the layer above or
  below, ``+-(o_a a + o_b b + d n) + i a + j b`` ("lattice up/down step")

Validity under nested sampling
------------------------------
The NS target is uniform over ``{x : E(x) < Emax}`` (and the configuration
constraints), so a proposal is valid with the bare ``E < Emax`` gate as long
as it is symmetric.

- Atom choice: uniform over the eligible atoms.  A displacement leaves the
  types unchanged, so the reverse move picks the same atom with the same
  probability.
- reinsert: the new position is drawn independently of the old one from the
  uniform distribution on the region.  Forward and reverse densities are
  both ``1 / V_region``.
- lattice_site: the jump set ``{i a + j b : |i|, |j| <= k} \\ {0}`` is closed
  under negation and drawn uniformly.
- layer_hop: the jump set ``{s (o + d n) + t : s = +-1, t in T}`` with
  ``T = {i a + j b : |i|, |j| <= k}`` is closed under negation because ``T``
  is, and is drawn uniformly.  This holds for any registry offset ``o``,
  e.g. ``(1/2, 1/2)`` on fcc(100) and ``(1/3, 1/3)`` on fcc(111).

After a jump, the atom's in-plane fractional coordinates are wrapped back
into the cell.  That adds an integer combination of the cell's ``a`` and
``b`` vectors, which leaves the periodic configuration, and hence the
energy, unchanged, and stops coordinates drifting without bound.

A jump out of the sampling region is rejected by the region constraint in
the MWG gate, not here.  None of these moves has a continuous step size, so
``step_size`` is ignored.

Single-walker functions, designed for shard_map(vmap(vmap(...))) wrapping.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxrens.sampling.base import MoveInfo
from jaxrens.surface import uniform_in_region


def _pick_atom(key, types, species: tuple[int, ...] | None):
    """Uniform index over the atoms whose type is in ``species``.

    Returns ``(index, has_atom)``; ``has_atom`` is False when no atom is
    eligible, in which case the proposal must be discarded.
    """
    n_atoms = types.shape[0]
    if species is None:
        return jax.random.randint(key, (), 0, n_atoms), jnp.asarray(True)
    eligible = jnp.isin(types, jnp.asarray(species, dtype=types.dtype))
    logits = jnp.where(eligible, 0.0, -jnp.inf)
    has_atom = jnp.any(eligible)
    # categorical over an all -inf row is undefined; fall back to a uniform
    # draw that is then discarded via ``has_atom``.
    logits = jnp.where(has_atom, logits, 0.0)
    return jax.random.categorical(key, logits), has_atom


def _wrap_in_plane(r, cell):
    """Wrap a position's ``a``/``b`` fractional coordinates into ``[0, 1)``."""
    frac = r @ jnp.linalg.inv(cell)
    frac = frac.at[:2].set(jnp.mod(frac[:2], 1.0))
    return frac @ cell


def _jump_table(a, b, max_jump: int, *, skip_zero: bool) -> np.ndarray:
    """All in-plane translations ``i a + j b`` with ``|i|, |j| <= max_jump``."""
    rng = range(-max_jump, max_jump + 1)
    vecs = [
        i * np.asarray(a) + j * np.asarray(b)
        for i in rng
        for j in rng
        if not (skip_zero and i == 0 and j == 0)
    ]
    return np.asarray(vecs, dtype=np.float32)


def _finish(backend, state, atom, new_r, likelihood_constraint, valid):
    """Evaluate the proposal and accept it if ``E < Emax``."""
    new_positions = state.positions.at[atom].set(new_r)
    result = backend(
        new_positions,
        state.types,
        state.cell,
        state.max_neighbors,
        ensemble_params=state.ensemble_params,
    )
    # ``energy < constraint`` so a NaN energy rejects.
    accepted = (result.energy < likelihood_constraint) & valid
    new_state = state.set(
        positions=jnp.where(accepted, new_positions, state.positions),
        energy=jnp.where(accepted, result.energy, state.energy),
        max_neighbor_count=jnp.maximum(
            state.max_neighbor_count,
            jnp.where(valid, result.max_neighbor_count, 0),
        ),
        overflow=state.overflow | (result.overflow & valid),
    )
    info = MoveInfo(
        accepted=accepted,
        log_likelihood=-new_state.energy,
        n_evaluations=1,
        reject_reason=jnp.where(accepted, 0, 1).astype(jnp.int32),
    )
    return new_state, info


def build_reinsert_kernel(
    backend: Any,
    cell_a: tuple[float, ...],
    cell_b: tuple[float, ...],
    normal: tuple[float, ...],
    z_lo: float,
    z_hi: float,
    species: tuple[int, ...] | None = None,
):
    """Move one atom to a uniformly random point of the sampling region.

    Args:
        backend: EnergyBackend instance.
        cell_a, cell_b: The cell's in-plane lattice vectors.
        normal: Unit surface normal.
        z_lo, z_hi: Bounds of the sampling region (heights).
        species: Type codes of the atoms that may move; ``None`` for all.

    Returns:
        step function: (rng_key, state, Emax) -> (new_state, MoveInfo)
    """

    def step(rng_key, state, likelihood_constraint):
        key_atom, key_pos = jax.random.split(rng_key)
        atom, has_atom = _pick_atom(key_atom, state.types, species)
        new_r = uniform_in_region(
            key_pos, 1, cell_a, cell_b, normal, z_lo, z_hi
        )[0].astype(state.positions.dtype)
        return _finish(
            backend, state, atom, new_r, likelihood_constraint, has_atom
        )

    return step


def build_lattice_site_kernel(
    backend: Any,
    lattice_a: tuple[float, ...],
    lattice_b: tuple[float, ...],
    max_jump: int = 1,
    species: tuple[int, ...] | None = None,
):
    """Translate one atom by a nonzero surface lattice vector.

    Args:
        backend: EnergyBackend instance.
        lattice_a, lattice_b: Primitive surface lattice vectors.
        max_jump: Largest ``|i|``, ``|j|`` in the jump ``i a + j b``.
        species: Type codes of the atoms that may jump; ``None`` for all.

    Returns:
        step function: (rng_key, state, Emax) -> (new_state, MoveInfo)
    """
    if max_jump < 1:
        raise ValueError(f"lattice_site max_jump must be >= 1, got {max_jump}")
    table = _jump_table(lattice_a, lattice_b, max_jump, skip_zero=True)
    n_jumps = table.shape[0]

    def step(rng_key, state, likelihood_constraint):
        key_atom, key_jump = jax.random.split(rng_key)
        atom, has_atom = _pick_atom(key_atom, state.types, species)
        jump = jnp.asarray(table, state.positions.dtype)[
            jax.random.randint(key_jump, (), 0, n_jumps)
        ]
        new_r = _wrap_in_plane(state.positions[atom] + jump, state.cell)
        return _finish(
            backend, state, atom, new_r, likelihood_constraint, has_atom
        )

    return step


def build_layer_hop_kernel(
    backend: Any,
    lattice_a: tuple[float, ...],
    lattice_b: tuple[float, ...],
    normal: tuple[float, ...],
    layer_spacing: float,
    registry_offset: tuple[float, float],
    max_jump: int = 1,
    species: tuple[int, ...] | None = None,
):
    """Translate one atom to a site of the adjacent layer above or below.

    Args:
        backend: EnergyBackend instance.
        lattice_a, lattice_b: Primitive surface lattice vectors.
        normal: Unit surface normal.
        layer_spacing: Distance between adjacent layers along the normal.
        registry_offset: In-plane offset between adjacent layers' sites, in
            units of ``(lattice_a, lattice_b)``.
        max_jump: Largest ``|i|``, ``|j|`` of the extra in-plane translation.
        species: Type codes of the atoms that may hop; ``None`` for all.

    Returns:
        step function: (rng_key, state, Emax) -> (new_state, MoveInfo)
    """
    if max_jump < 0:
        raise ValueError(f"layer_hop max_jump must be >= 0, got {max_jump}")
    a = np.asarray(lattice_a, np.float32)
    b = np.asarray(lattice_b, np.float32)
    up = (
        registry_offset[0] * a
        + registry_offset[1] * b
        + layer_spacing * np.asarray(normal, np.float32)
    )
    table = _jump_table(a, b, max_jump, skip_zero=False)
    n_jumps = table.shape[0]

    def step(rng_key, state, likelihood_constraint):
        key_atom, key_sign, key_jump = jax.random.split(rng_key, 3)
        atom, has_atom = _pick_atom(key_atom, state.types, species)
        dtype = state.positions.dtype
        sign = jnp.where(jax.random.bernoulli(key_sign), 1.0, -1.0).astype(
            dtype
        )
        t = jnp.asarray(table, dtype)[
            jax.random.randint(key_jump, (), 0, n_jumps)
        ]
        jump = sign * jnp.asarray(up, dtype) + t
        new_r = _wrap_in_plane(state.positions[atom] + jump, state.cell)
        return _finish(
            backend, state, atom, new_r, likelihood_constraint, has_atom
        )

    return step

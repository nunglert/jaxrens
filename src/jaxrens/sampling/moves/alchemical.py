"""Alchemical move kernels for nested sampling.

- build_morph_kernel: change one atom's species (semi-grand-canonical)

Single-walker function, designed for shard_map(vmap(vmap(...))) wrapping.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jaxrens.sampling.base import MoveInfo
from jaxrens.unvalidated import unvalidated


@unvalidated(
    concern=("no production NS run has used this move."),
    since="0.2.2",
    clears_when=(
        "Production sGC runs delivering correct physics for a binary system."
    ),
)
def build_morph_kernel(
    backend: Any,
    n_species: int,
    species: tuple[int, ...] | None = None,
):
    """Build an atom morph kernel.

    Selects a random atom, changes its type to a random different species,
    and accepts if the new energy is below the NS constraint.

    With ``species`` set, only atoms of those type codes are picked, and
    they only morph among those codes.  The number of atoms in the scope
    is then invariant, so picking uniformly among them and drawing the new
    code uniformly among the other ``len(species) - 1`` keeps the proposal
    symmetric.  Slab runs use this to keep mobile atoms off the slab's
    elements (and, with ghosts, to morph only between an adsorbate and the
    ghost species).

    Args:
        backend: EnergyBackend instance.
        n_species: Total number of distinct species (codes ``0..n-1``);
            used when ``species`` is ``None``.
        species: Type codes to morph among, or ``None`` for all.

    Returns:
        step function: (rng_key, state, Emax) -> (new_state, MoveInfo)
    """

    if species is not None and len(set(species)) < 2:
        raise ValueError(
            f"alchemical morph species={species} needs at least two "
            "distinct type codes to morph between."
        )
    codes = None if species is None else tuple(sorted(set(species)))

    def step(rng_key, state, likelihood_constraint):
        key_atom, key_species = jax.random.split(rng_key)

        n_atoms = state.positions.shape[0]
        if codes is None:
            atom_idx = jax.random.randint(key_atom, (), 0, n_atoms)
            in_scope = jnp.asarray(True)
            current_type = state.types[atom_idx]
            candidate = jax.random.randint(key_species, (), 0, n_species - 1)
            new_type = candidate + (candidate >= current_type).astype(
                jnp.int32
            )
        else:
            codes_arr = jnp.asarray(codes, dtype=state.types.dtype)
            eligible = jnp.isin(state.types, codes_arr)
            in_scope = jnp.any(eligible)
            logits = jnp.where(eligible, 0.0, -jnp.inf)
            atom_idx = jax.random.categorical(
                key_atom, jnp.where(in_scope, logits, 0.0)
            )
            current_type = state.types[atom_idx]
            # Uniform over the scope's codes other than the current one.
            slot = jnp.argmax(codes_arr == current_type)
            candidate = jax.random.randint(key_species, (), 0, len(codes) - 1)
            candidate = candidate + (candidate >= slot).astype(jnp.int32)
            new_type = codes_arr[candidate]

        new_types = state.types.at[atom_idx].set(new_type)
        result = backend(
            state.positions,
            new_types,
            state.cell,
            state.max_neighbors,
            ensemble_params=state.ensemble_params,
        )
        new_energy, count, overflow = (
            result.energy,
            result.max_neighbor_count,
            result.overflow,
        )

        accepted = (new_energy < likelihood_constraint) & in_scope

        new_state = state.set(
            types=jnp.where(accepted, new_types, state.types),
            energy=jnp.where(accepted, new_energy, state.energy),
            max_neighbor_count=jnp.maximum(state.max_neighbor_count, count),
            overflow=state.overflow | overflow,
        )

        info = MoveInfo(
            accepted=accepted,
            log_likelihood=-new_state.energy,
            n_evaluations=1,
        )

        return new_state, info

    return step

"""Frozen environment: an energy backend with fixed atoms folded in.

For slab nested sampling the substrate atoms never move.  Rather than carry
them in every walker and teach every move kernel to leave them alone, the
walker state holds only the mobile atoms and this wrapper re-attaches the
fixed ones on every evaluation::

    E(mobile) = inner([fixed; mobile]) - e_ref

Every existing move then acts on mobile atoms only, by construction.

``e_ref`` (the bare-slab energy) is a constant shift.  It changes nothing in
nested sampling, but without it the large slab energy swamps per-atom
quantities such as ``init.start_energy_ceiling_per_atom``, which are scaled
by the number of *mobile* atoms.

Placement in the Hamiltonian stack: the resolver wraps the soft-core
Hamiltonian, and the runtime then adds the ensemble term on top::

    Hamiltonian(FrozenEnvironment(Hamiltonian(model, [softcore])), [ensemble])

so the soft core sees mobile-fixed pairs, while ``-mu N`` counts only the
mobile atoms.  The wrapper exposes the model metadata the rest of the code
reads through :func:`~jaxrens.backends.hamiltonian.unwrap_model`
explicitly, never through ``__getattr__`` forwarding (see the Hamiltonian
module docstring for why).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from jaxrens.backends.base import BackendResult, eval_energy_and_forces


class FrozenEnvironment:
    """Wrap ``inner`` so a fixed set of atoms is always present.

    Args:
        inner: Backend evaluated on the full (fixed + mobile) system.
        fixed_positions: ``(F, 3)`` positions of the fixed atoms.
        fixed_types: ``(F,)`` type codes of the fixed atoms.
        e_ref: Constant subtracted from every energy.
    """

    def __init__(
        self,
        inner: Any,
        fixed_positions: Any,
        fixed_types: Any,
        e_ref: float = 0.0,
    ):
        if isinstance(inner, FrozenEnvironment):
            raise TypeError("FrozenEnvironment must not be nested.")
        self.inner = inner
        self.fixed_positions = jnp.asarray(
            np.asarray(fixed_positions), dtype=jnp.float32
        )
        self.fixed_types = jnp.asarray(
            np.asarray(fixed_types), dtype=jnp.int32
        )
        self.n_fixed = int(self.fixed_positions.shape[0])
        self.e_ref = float(e_ref)
        self.r_cutoff = getattr(inner, "r_cutoff", None)
        self._bind_capabilities()

    # -- helpers -----------------------------------------------------------

    def _model(self) -> Any:
        from jaxrens.backends.hamiltonian import unwrap_model

        return unwrap_model(self.inner)

    def full_positions(self, positions: jnp.ndarray) -> jnp.ndarray:
        fixed = self.fixed_positions.astype(positions.dtype)
        return jnp.concatenate([fixed, positions], axis=-2)

    def full_types(self, types: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate(
            [self.fixed_types.astype(types.dtype), types], axis=-1
        )

    def with_terms(self, *terms: Any) -> Any:
        """A Hamiltonian with ``terms`` added on top of this wrapper.

        Mirrors ``Hamiltonian.with_terms`` so callers can add the ensemble
        term without knowing whether the backend is a slab wrapper.  The
        terms see only the mobile atoms (``-mu N`` counts mobile atoms).
        """
        from jaxrens.backends.hamiltonian import Hamiltonian

        return Hamiltonian(self, terms)

    def with_e_ref(self, e_ref: float) -> FrozenEnvironment:
        return FrozenEnvironment(
            self.inner, self.fixed_positions, self.fixed_types, e_ref
        )

    # -- EnergyBackend protocol -------------------------------------------

    def __call__(
        self,
        positions: jnp.ndarray,
        species: jnp.ndarray,
        cell: jnp.ndarray,
        max_neighbors: int,
        ensemble_params: dict[str, Any] | None = None,
    ) -> BackendResult:
        res = self.inner(
            self.full_positions(positions),
            self.full_types(species),
            cell,
            max_neighbors,
        )
        return res._replace(energy=res.energy - self.e_ref, forces=None)

    def energy_and_forces(
        self,
        positions: jnp.ndarray,
        species: jnp.ndarray,
        cell: jnp.ndarray,
        max_neighbors: int,
        ensemble_params: dict[str, Any] | None = None,
    ) -> BackendResult:
        res = eval_energy_and_forces(
            self.inner,
            self.full_positions(positions),
            self.full_types(species),
            cell,
            max_neighbors,
        )
        f = self.n_fixed
        return res._replace(
            energy=res.energy - self.e_ref,
            forces=res.forces[..., f:, :],
            forces_members=(
                None
                if res.forces_members is None
                else res.forces_members[..., f:, :]
            ),
        )

    # -- model metadata read via unwrap_model --------------------------------
    #
    # Set per instance in ``_bind_capabilities`` so ``hasattr`` probes stay
    # truthful: an LJ model has no ``max_neighbors_for``, so neither does the
    # wrapper around it.

    def _bind_capabilities(self) -> None:
        model = self._model()
        if hasattr(model, "atomic_numbers"):
            self.atomic_numbers = model.atomic_numbers
        if hasattr(model, "max_neighbors_for"):

            def max_neighbors_for(positions, cell):
                return model.max_neighbors_for(
                    self.full_positions(positions), cell
                )

            self.max_neighbors_for = max_neighbors_for

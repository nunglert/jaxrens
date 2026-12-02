"""MoveKernel: declarative description of an MC move type.

Used by the MWG factory (build_mwg) to assemble move kernels and
dispatch weights without the user touching build_kernel directly.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import field
from typing import Any


@dataclasses.dataclass(frozen=True)
class MoveKernel:
    """Describes one move type for the MWG sampler.

    Attributes:
        name: Human-readable label (e.g. "random_walk", "volume").
        build_kernel: Reference to the module's build_kernel function.
            Signature: build_kernel(energy_fn, params, ``**kernel_kwargs``)
            -> step_fn(rng_key, state, likelihood_constraint) -> (state, MoveInfo)
        kernel_kwargs: Extra keyword arguments forwarded to build_kernel
            (e.g. n_reflect for Galilean, n_atoms for volume).
        weight: Relative probability of selecting this move type.
            Weights are normalized to probabilities by the MWG factory.
        step_size: Per-move step size. Injected into MCState.step_size
            before calling the move's step_fn.
        adjust_factor: Step-size factor of this move's adaptation (grow by
            it, shrink by its inverse).  ``None`` uses the run-wide factor
            passed to ``build_adapt_step``.
        adaptive: Whether the step-size adaptation tunes ``step_size``.
            False for moves whose acceptance is set by a discrete choice
            (a jump on a grid) rather than by ``step_size``: there the step
            size only scales a small noise, chasing an acceptance target
            with it is pointless, so it stays at its configured value.
        extra_state_fields: Move-specific fields to add to MCState.
            Keys are field names, values are (type, initializer_fn) tuples.
            The initializer is called as
            ``initializer(positions, types, cell=cell)`` for each walker and
            must return the initial value for that field; initializers that
            do not need the cell simply ignore it.
            Example for Galilean::

                {"direction": (jnp.ndarray, lambda pos, types, cell: jnp.zeros_like(pos))}

            The MWG factory unions extra_state_fields from all descriptors
            to build the MCState class dynamically.
        reject_reasons: Set of reject-reason bucket names this move can emit.
            Valid values: "energy", "cell", "prior". "accepted" (bucket 0) is
            always relevant and is excluded from this set. Used by the monitor
            to suppress uninformative zero-columns in the reject breakdown.
            Default is frozenset({"energy"}) — energy-only rejection.
        mutates: Set of state *aspects* this move writes — a subset of
            {"positions", "cell", "types"} (see jaxrens.constraints). A
            configuration constraint gates this move only when the move
            mutates an aspect the constraint depends on; the pairing is
            computed once, statically, in ``build_mwg``. The default is the
            full aspect set, so a move that forgets to declare its mutations
            is conservatively gated by every constraint (never silently
            skipped) rather than bypassing one.
        records_proposal: Whether the kernel fills the ``proposal_*``
            fields of ``MoveInfo`` (the configuration it proposed), so that
            a ``ProposalRecorder`` can keep it when the energy contour
            rejects it.  Such a move must not change atom types.
    """

    name: str
    build_kernel: Callable
    kernel_kwargs: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0
    step_size: float = 0.1
    step_size_max: float = 10.0
    min_rate: float = 0.25
    max_rate: float = 0.65
    adjust_factor: float | None = None
    adaptive: bool = True
    extra_state_fields: dict[str, tuple[type, Callable]] = field(
        default_factory=dict
    )
    reject_reasons: frozenset[str] = field(
        default_factory=lambda: frozenset({"energy"})
    )
    mutates: frozenset[str] = field(
        default_factory=lambda: frozenset({"positions", "cell", "types"})
    )
    records_proposal: bool = False

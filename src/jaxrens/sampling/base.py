"""The value every move step returns.

Lives next to the move kernels that produce it and the MWG wrapper that
consumes it, mirroring ``jaxrens.backends.base`` for the energy contract.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

import jaxrens._jax_init  # noqa: F401 -- pins jax_enable_x64=False before any JAX op


class MoveInfo(NamedTuple):
    """Metadata returned by every move step.

    ``reject_reason`` is an int32 scalar:
        0 = accepted
        1 = rejected by likelihood constraint (energy >= emax)
        2 = rejected by cell-geometry constraint (max/min vol, aspect)
        3 = rejected by move-specific prior (e.g. volume V^N factor)
        4 = rejected by a configuration constraint (e.g. minimum distance);
            see jaxrens.constraints. Set by the MWG constraint gate, not by
            the move kernels themselves.

    Moves that only reject by the likelihood constraint (random_walk,
    galilean, etc.) may leave ``reject_reason`` at 0 (default) — callers
    that want per-reason stats should rely on ``accepted`` for those moves.

    ``move_idx`` is the integer index of the move type that was executed,
    as assigned by the MWG wrapper (0-based, matching move_descriptors order).
    Individual move kernels leave this at 0 (default); the MWG step_fn
    overwrites it with the actual chosen index before returning.

    The ``proposal_*`` fields describe the configuration the move proposed,
    accepted or not.  They are only filled by moves whose descriptor sets
    ``records_proposal``, and only kept by ``build_mwg`` when it is given a
    ``ProposalRecorder`` (see :mod:`jaxrens.sampling.rejected`); otherwise
    they are ``None``.  ``proposal_valid`` is False when the proposal broke
    a move-specific rule (cell geometry, a hop that missed its gallery), so
    that its energy alone did not decide the rejection.
    ``proposal_eligible`` is set by the MWG wrapper: the proposal was
    rejected by the energy contour alone, by less than the recorder's
    ``max_excess_per_atom``, and comes from a selected move.
    ``proposal_slots`` is a placeholder whose length (static) is the
    recorder's ``n_slots``, the number of proposals ``ns_step`` draws per
    iteration; its values are unused.
    """

    accepted: jnp.ndarray  # bool scalar
    log_likelihood: jnp.ndarray  # float scalar
    n_evaluations: int
    # NumPy (not jnp) scalars: a ``jnp.int32(0)`` default would execute a JAX
    # op at class-definition (import) time, forcing JAX to bring up a backend
    # — including a CUDA probe that errors on GPU-less nodes — even for
    # import-only consumers like ``jaxrens dump-schema``.  ``np.int32(0)``
    # carries the same int32 dtype without touching a device.
    reject_reason: jnp.ndarray = np.int32(0)
    move_idx: jnp.ndarray = np.int32(0)
    n_grad_evaluations: int = np.int32(0)
    proposal_positions: jnp.ndarray | None = None
    proposal_cell: jnp.ndarray | None = None
    proposal_energy: jnp.ndarray | None = None
    proposal_valid: jnp.ndarray | None = None
    proposal_eligible: jnp.ndarray | None = None
    proposal_slots: jnp.ndarray | None = None

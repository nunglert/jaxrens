"""Proposals rejected by the NS energy contour, kept for active learning.

A nested-sampling run driven by a machine-learned potential never visits a
configuration the model puts too high in energy: every move towards it is
rejected by the contour, so the error never reaches a training set built
from the dead points.  The configurations those moves proposed are a
direct sample of where the model blocks the sampler.

Jump moves (``gallery_hop``, ``layer_slide``, ``stacking_shift``) report
what they proposed (``MoveInfo.proposal_*``).  Given a
:class:`ProposalRecorder`, ``build_mwg`` marks a proposal *eligible* when:

* the energy contour alone rejected it (``reject_reason == 1``, the move's
  own validity rules and the configuration constraints hold);
* its energy is above the contour by less than ``max_excess_per_atom``
  times the number of atoms;
* it comes from a selected move.

``ns_step`` keeps one eligible proposal per iteration, drawn uniformly over
all of that iteration's eligible proposals.  The walked chains run in
parallel and cannot share a buffer, so each chain keeps one with reservoir
sampling (:func:`update_reservoir`: the k-th eligible proposal replaces the
kept one with probability 1/k), and :func:`pick_one` then draws one chain
with probability proportional to how many eligible proposals it saw.  The
draws use keys folded off the step keys, so recording leaves the moves'
random draws, and thus the sampling, unchanged; only the last float32 bits
of some energies can differ, since XLA compiles the step differently.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class ProposalRecorder:
    """Which rejected proposals ``build_mwg`` marks as eligible.

    Attributes:
        max_excess_per_atom: Largest ``(E_proposal - E_max) / n_atoms``
            (energy units of the backend; the full NS potential, enthalpy
            in NpT) for a rejected proposal to be kept.  Must be positive;
            ``inf`` keeps every energy rejection.
        moves: Names of the moves to record.  ``None`` selects every move
            that records proposals and jumps on a grid (non-adaptive), i.e.
            not the continuous slides.
    """

    max_excess_per_atom: float
    moves: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        excess = self.max_excess_per_atom
        if math.isnan(excess) or not excess > 0:
            raise ValueError(
                f"ProposalRecorder: max_excess_per_atom must be positive, got "
                f"{self.max_excess_per_atom!r}."
            )
        if self.moves is not None:
            object.__setattr__(self, "moves", tuple(self.moves))

    def selected(self, descriptors: Sequence[Any]) -> tuple[bool, ...]:
        """One flag per move descriptor: is it recorded?

        Raises:
            ValueError: A requested name is not a move of the run, or names
                a move that does not record its proposals.
        """
        if self.moves is None:
            return tuple(
                bool(d.records_proposal) and not d.adaptive
                for d in descriptors
            )
        by_name = {d.name: d for d in descriptors}
        for name in self.moves:
            if name not in by_name:
                raise ValueError(
                    f"ProposalRecorder: no move named {name!r}; the moves "
                    f"are {sorted(by_name)}."
                )
            if not by_name[name].records_proposal:
                recording = sorted(
                    d.name for d in descriptors if d.records_proposal
                )
                raise ValueError(
                    f"ProposalRecorder: move {name!r} does not record its "
                    f"proposals; the moves that do are {recording}."
                )
        wanted = set(self.moves)
        return tuple(d.name in wanted for d in descriptors)


def empty_reservoir(walker: Any) -> dict[str, jax.Array]:
    """An empty one-slot reservoir shaped like ``walker`` (one chain)."""
    return {
        "count": jnp.zeros((), dtype=jnp.int32),
        "positions": jnp.zeros_like(walker.positions),
        "cell": jnp.zeros_like(walker.cell),
        "types": walker.types,
        "energy": jnp.zeros_like(walker.energy),
        "move_idx": jnp.zeros((), dtype=jnp.int32),
    }


def update_reservoir(
    reservoir: dict[str, jax.Array],
    info: Any,
    types: jax.Array,
    key: jax.Array,
) -> dict[str, jax.Array]:
    """Offer one step's proposal to the reservoir.

    Args:
        reservoir: From :func:`empty_reservoir` or a previous update.
        info: The step's ``MoveInfo``, with ``proposal_eligible`` set.
        types: Atom types of the proposal (the walker's, before the move).
        key: PRNG key for the replacement draw.
    """
    eligible = info.proposal_eligible
    count = reservoir["count"] + eligible.astype(jnp.int32)
    # The k-th eligible proposal replaces the kept one with probability 1/k.
    take = eligible & (jax.random.uniform(key) * count < 1.0)

    def keep(new, old):
        return jnp.where(take, new, old)

    return {
        "count": count,
        "positions": keep(info.proposal_positions, reservoir["positions"]),
        "cell": keep(info.proposal_cell, reservoir["cell"]),
        "types": keep(types, reservoir["types"]),
        "energy": keep(info.proposal_energy, reservoir["energy"]),
        "move_idx": keep(
            info.move_idx.astype(jnp.int32), reservoir["move_idx"]
        ),
    }


def pick_one(
    reservoirs: dict[str, jax.Array], key: jax.Array
) -> dict[str, jax.Array]:
    """One proposal out of the chains' reservoirs (leading chain axis).

    A chain is drawn with probability proportional to its ``count``, so
    every eligible proposal of the iteration is equally likely.

    Returns:
        The kept proposal's ``positions``, ``cell``, ``types``, ``energy``,
        ``move_idx``, plus ``found`` (any eligible proposal at all) and
        ``n_eligible`` (how many there were).  With ``found`` False the
        configuration fields are meaningless.
    """
    counts = reservoirs["count"]
    total = jnp.sum(counts)
    logits = jnp.where(
        counts > 0,
        jnp.log(jnp.maximum(counts, 1).astype(jnp.float32)),
        -jnp.inf,
    )
    # All -inf when nothing was eligible: draw from a flat row instead.
    logits = jnp.where(total > 0, logits, 0.0)
    chain = jax.random.categorical(key, logits)
    picked = {
        name: reservoirs[name][chain]
        for name in ("positions", "cell", "types", "energy", "move_idx")
    }
    picked["found"] = total > 0
    picked["n_eligible"] = total.astype(jnp.int32)
    return picked

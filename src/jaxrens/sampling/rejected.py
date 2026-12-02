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

Two ways of keeping them, alone or together:

* ``single``: one proposal of every ``output.traj_interval``-th
  iteration;
* ``batch_interval = X``: X proposals of every X-th iteration, all from
  that one iteration.

``ns_step`` draws ``K`` proposals per iteration (``K = X``, or 1 without
batches), uniformly without replacement over all of that iteration's
eligible proposals (``single`` uses the first only).  The walked chains run in parallel and cannot share a
buffer, so each chain keeps ``K`` of its own with reservoir sampling
(:func:`update_reservoir`), and :func:`draw_proposals` then draws from the
chains' reservoirs in proportion to how many eligible proposals each one
saw.  The first draw alone is a uniform pick: it is the single
proposal, so on an iteration that is both, that one is also one of the
batch.  The
draws use keys folded off the step keys, so
recording leaves the moves' random draws, and thus the sampling,
unchanged; only the last float32 bits of some energies can differ, since
XLA compiles the step differently.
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
        single: Keep one proposal of every ``output.traj_interval``-th
            iteration.
        batch_interval: Every ``batch_interval`` iterations, keep
            ``batch_interval`` proposals of that iteration.  ``None``
            (default): no batches.
    """

    max_excess_per_atom: float
    moves: tuple[str, ...] | None = None
    single: bool = True
    batch_interval: int | None = None

    def __post_init__(self) -> None:
        excess = self.max_excess_per_atom
        if math.isnan(excess) or not excess > 0:
            raise ValueError(
                f"ProposalRecorder: max_excess_per_atom must be positive, got "
                f"{self.max_excess_per_atom!r}."
            )
        if self.moves is not None:
            object.__setattr__(self, "moves", tuple(self.moves))
        if self.batch_interval is not None and self.batch_interval < 1:
            raise ValueError(
                f"ProposalRecorder: batch_interval must be >= 1, got "
                f"{self.batch_interval!r}."
            )
        if not self.single and self.batch_interval is None:
            raise ValueError(
                "ProposalRecorder: nothing to keep; set single or "
                "batch_interval."
            )

    @property
    def n_slots(self) -> int:
        """Proposals ``ns_step`` draws per iteration."""
        return self.batch_interval or 1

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


def empty_reservoir(walker: Any, n_slots: int) -> dict[str, jax.Array]:
    """An empty reservoir of ``n_slots`` proposals shaped like ``walker``."""
    return {
        "count": jnp.zeros((), dtype=jnp.int32),
        "positions": jnp.zeros((n_slots, *walker.positions.shape)),
        "cell": jnp.zeros((n_slots, *walker.cell.shape)),
        "types": jnp.broadcast_to(
            walker.types, (n_slots, *walker.types.shape)
        ),
        "energy": jnp.zeros((n_slots, *jnp.shape(walker.energy))),
        "move_idx": jnp.zeros((n_slots,), dtype=jnp.int32),
    }


def update_reservoir(
    reservoir: dict[str, jax.Array],
    info: Any,
    types: jax.Array,
    key: jax.Array,
) -> dict[str, jax.Array]:
    """Offer one step's proposal to the reservoir.

    Reservoir sampling with ``K`` slots: the first ``K`` eligible proposals
    fill the slots in order; the k-th one after that is kept with
    probability ``K/k``, in a uniformly drawn slot.  The slots then hold a
    uniform sample of the eligible proposals seen so far.

    Args:
        reservoir: From :func:`empty_reservoir` or a previous update.
        info: The step's ``MoveInfo``, with ``proposal_eligible`` set.
        types: Atom types of the proposal (the walker's, before the move).
        key: PRNG key for the replacement draws.
    """
    n_slots = reservoir["move_idx"].shape[0]
    eligible = info.proposal_eligible
    count = reservoir["count"] + eligible.astype(jnp.int32)
    filling = count <= n_slots
    take = eligible & (filling | (jax.random.uniform(key) * count < n_slots))
    slot = jnp.where(
        filling,
        jnp.maximum(count - 1, 0),
        jax.random.randint(jax.random.fold_in(key, 1), (), 0, n_slots),
    )

    def keep(new, old):
        return old.at[slot].set(jnp.where(take, new, old[slot]))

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


def draw_proposals(
    reservoirs: dict[str, jax.Array], key: jax.Array
) -> dict[str, jax.Array]:
    """Up to ``K`` proposals out of the chains' reservoirs (leading chain axis).

    Draws without replacement, uniformly over all the eligible proposals
    the chains saw: each draw picks a chain with probability proportional
    to how many of its proposals are left, then one of its unused slots.
    A chain's slots are a uniform sample of what it saw, so this is the
    same as drawing from all of them.

    Returns:
        ``positions``, ``cell``, ``types``, ``energy``, ``move_idx`` with a
        leading ``(K,)`` axis, ``filled`` ``(K,)`` (which entries hold a
        proposal: the first ``min(K, n_eligible)``) and ``n_eligible`` (how
        many proposals were eligible).
    """
    counts = reservoirs["count"]
    n_chains, n_slots = reservoirs["move_idx"].shape
    stored = jnp.minimum(counts, n_slots)
    in_use = jnp.arange(n_slots)[None, :] < stored[:, None]

    def draw(carry, key):
        used, n_used = carry
        free = in_use & ~used
        # Each free slot of a chain stands for an equal share of the
        # chain's remaining proposals.
        weight = (counts - n_used) / jnp.maximum(stored - n_used, 1)
        logits = jnp.where(
            free, jnp.log(jnp.maximum(weight, 1e-30))[:, None], -jnp.inf
        )
        any_free = jnp.any(free)
        # All -inf once every proposal is drawn: draw from a flat row.
        logits = jnp.where(any_free, logits, 0.0)
        flat = jax.random.categorical(key, logits.ravel())
        chain, slot = flat // n_slots, flat % n_slots
        used = used.at[chain, slot].set(used[chain, slot] | any_free)
        n_used = n_used.at[chain].add(any_free.astype(jnp.int32))
        return (used, n_used), (chain, slot, any_free)

    init = (
        jnp.zeros((n_chains, n_slots), dtype=bool),
        jnp.zeros((n_chains,), dtype=jnp.int32),
    )
    _, (chain, slot, filled) = jax.lax.scan(
        draw, init, jax.random.split(key, n_slots)
    )
    picked = {
        name: reservoirs[name][chain, slot]
        for name in ("positions", "cell", "types", "energy", "move_idx")
    }
    picked["filled"] = filled
    picked["n_eligible"] = jnp.sum(counts).astype(jnp.int32)
    return picked

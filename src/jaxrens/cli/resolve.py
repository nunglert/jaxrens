"""Resolution layer: pydantic schemas -> library dataclasses.

``resolve`` is the single seam between the CLI config layer and the
library core.  It always returns one :class:`ResolvedConfig` carrying a
``batcher`` field that picks the execution topology:

* ``SingleRun()`` when the YAML implies a single NS run (scalar
  ``ensemble.pressure``, no inter-RE replica-axis list).
* ``PmapVmapRuns(n_gpu, n_per_gpu)`` when the YAML implies multiple
  replicas (list-valued pressure, ``inter_re.composition_targets``,
  ``inter_re.chemical_potentials``).

There is no longer a separate "cohort" (independent sequential) path.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jaxrens._jax_init  # noqa: F401 -- pins jax_enable_x64=False before any JAX op
from jaxrens.backends.base import BackendResult, EnergyBackend
from jaxrens.backends.ensemble import EnsembleTerm
from jaxrens.backends.frozen import FrozenEnvironment
from jaxrens.backends.hamiltonian import Hamiltonian, unwrap_model
from jaxrens.cli.schema.adaptation import (
    AdaptationSpec,
    ResolvedAdaptationPolicy,
)
from jaxrens.cli.schema.backend import LJBackendSpec
from jaxrens.cli.schema.cell import CellSpec
from jaxrens.cli.schema.ensemble import SemiGrandEnsembleSpec
from jaxrens.cli.schema.init import InitSpec
from jaxrens.cli.schema.moves import LayeredMoveSpec
from jaxrens.cli.schema.root import RootSpec
from jaxrens.cli.schema.termination import IterationTerminationSpec
from jaxrens.constraints.base import ConstraintDescriptor, with_environment
from jaxrens.constraints.region import region_descriptor
from jaxrens.init.cells import cell_shape_walk, sample_initial_volume
from jaxrens.init.positions import (
    grid_positions_in_cell,
    uniform_positions_in_cell,
)
from jaxrens.init.rejection import rejection_sample_positions
from jaxrens.init.restart import (
    BatchedRestart,
    RestartBundle,
    load_restart,
    load_restart_batched,
)
from jaxrens.init.structure import load_structure
from jaxrens.init.walker_set import load_walker_set
from jaxrens.sampling.batch_descriptor import (
    BatchDescriptor,
    PmapVmapRuns,
    SingleRun,
)
from jaxrens.sampling.move_kernel import MoveKernel
from jaxrens.sampling.moves.layered_moves import SheetInfo, check_sheets
from jaxrens.sampling.nested_sampling import _choose_starting_bucket
from jaxrens.sampling.termination import (
    IterationTermination,
    PriorMassTermination,
    TerminationCriterion,
)
from jaxrens.state.config import (
    BackendConfig,
    MoveConfig,
    NSConfig,
    OutputConfig,
)
from jaxrens.surface import (
    SurfaceGeometry,
    build_surface_geometry,
    min_real_distance,
    uniform_in_region,
)
from jaxrens.utils.cell import (
    c_in_plane_reduced,
    get_volume,
    min_aspect_ratio,
    worst_tilt_aspect,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Interval-unit scaling (RootSpec.interval_units = "absolute" | "per_walker")
# ---------------------------------------------------------------------------


def _scale_interval(v: int | float | None, *, factor: float) -> int | None:
    """Scale one iteration-counted field for the resolver.

    * ``None`` (e.g. unset ``run.max_iterations``) passes through unchanged.
    * Numeric values are multiplied by ``factor`` and cast to int via
      ``round``; the result is clamped to ``>= 1`` so that a per-walker
      ``snapshot_interval: 0.001`` does not collapse to zero.
    """
    if v is None:
        return None
    scaled = round(float(v) * factor)
    return max(1, int(scaled))


def _apply_interval_units(root: RootSpec) -> RootSpec:
    """Return a new RootSpec with the 8 interval fields scaled to absolute iters.

    When ``root.interval_units == "absolute"`` this is a no-op apart from
    rounding any float values down to int (so the downstream runtime
    dataclasses always see ints).  When ``"per_walker"`` every affected field
    is multiplied by ``root.run.n_live / root.run.n_cull`` first: a sweep is
    ``n_live`` culled walkers, and every iteration culls ``n_cull`` of them.

    The scaled fields:
        output.{info,traj,snapshot,checkpoint}_interval
        output.{temperature_lag_interval,temperature_interval}
        output.{acc_rates_interval,max_neighbors_interval}
        output.collision_check_interval
        output.flush_interval
        run.max_iterations  (None preserved)
        termination[iteration].max_iterations
        inter_re.re_interval
        adaptation.adjust_interval
    """
    factor = (
        root.run.n_live / root.run.n_cull
        if root.interval_units == "per_walker"
        else 1
    )

    output_upd = {
        name: _scale_interval(getattr(root.output, name), factor=factor)
        for name in (
            "info_interval",
            "traj_interval",
            "snapshot_interval",
            "checkpoint_interval",
            "temperature_lag_interval",
            "temperature_interval",
            "acc_rates_interval",
            "max_neighbors_interval",
            "collision_check_interval",
            "flush_interval",
        )
    }
    run_upd = {
        "max_iterations": _scale_interval(
            root.run.max_iterations, factor=factor
        ),
    }
    adaptation_upd = {
        "adjust_interval": _scale_interval(
            root.adaptation.adjust_interval,
            factor=factor,
        ),
    }

    update: dict[str, Any] = {
        "output": root.output.model_copy(update=output_upd),
        "run": root.run.model_copy(update=run_upd),
        "adaptation": root.adaptation.model_copy(update=adaptation_upd),
    }

    if root.inter_re is not None:
        update["inter_re"] = root.inter_re.model_copy(
            update={
                "re_interval": _scale_interval(
                    root.inter_re.re_interval, factor=factor
                )
            },
        )

    if root.termination is not None:
        update["termination"] = [
            (
                t.model_copy(
                    update={
                        "max_iterations": _scale_interval(
                            t.max_iterations,
                            factor=factor,
                        ),
                    },
                )
                if isinstance(t, IterationTerminationSpec)
                else t
            )
            for t in root.termination
        ]

    return root.model_copy(update=update)


# ---------------------------------------------------------------------------
# ResolvedInit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedInit:
    """Holds the resolved initial state arrays for a single run.

    Arrays are None when not computable at resolution time (e.g., energies
    require the backend, which is evaluated separately).
    """

    initial_positions: Any  # shape: (n_live, n_atoms, 3) or None
    initial_types: Any  # shape: (n_live, n_atoms) dtype int32 or None
    initial_cells: Any  # shape: (n_live, 3, 3) or None
    initial_energies: Any  # shape: (n_live,) or None — None until evaluated
    initial_max_neighbor_counts: Any = None  # shape: (n_live,) int32 or None
    symbol_map: dict[int, str] | None = None
    # ``RestartBundle`` for single-replica restart; ``list[list[RestartBundle]]``
    # of shape ``(n_gpu, n_per_gpu)`` for multi-replica restart; ``None`` when
    # starting fresh.  Consumer (``cli/run.py``) dispatches by isinstance.
    restart_state: RestartBundle | list[list[RestartBundle]] | None = None


def _check_initial_constraints(
    descriptors: tuple[ConstraintDescriptor, ...],
    resolved_init: ResolvedInit,
) -> None:
    """Fail fast if any initial walker violates a configuration constraint.

    The MWG constraint gate assumes every walker entering a step already
    satisfies the constraints (a move can then only be *blamed* for a new
    violation). That invariant is established here: a starting configuration
    that is already illegal is a user error, reported before the run begins.
    """
    positions = jnp.asarray(resolved_init.initial_positions)
    types = jnp.asarray(resolved_init.initial_types)
    # The multi-replica path stacks walkers as ``(n_total, K, n_atoms, 3)``
    # while the single-replica path is already ``(n_live, n_atoms, 3)``.
    # Collapse any leading replica/live axes into one flat walker axis so a
    # single vmap feeds the predicate per-walker ``(n_atoms, 3)`` / ``(3, 3)``
    # arrays in both layouts (otherwise the cell stays batched and
    # ``pairwise_distances`` fails to broadcast).  ``types`` carries the same
    # leading axes (batched ``(n_total, K, n_atoms)`` / ``(n_live, n_atoms)``
    # since the ResolvedInit types contract became per-walker) and must be
    # flattened the same way, or vmap sees mismatched mapped-axis sizes.
    n_atoms = positions.shape[-2]
    positions = positions.reshape(-1, n_atoms, 3)
    types = types.reshape(-1, n_atoms)
    n_walkers = int(positions.shape[0])
    cells = resolved_init.initial_cells
    cells = (
        jnp.zeros((n_walkers, 3, 3))
        if cells is None
        else jnp.asarray(cells).reshape(n_walkers, 3, 3)
    )

    for desc in descriptors:
        predicate = desc.build(**desc.build_kwargs)
        valid = jax.vmap(lambda p, t, c: predicate(p, t, c))(
            positions, types, cells
        )
        valid = np.asarray(valid)
        if not valid.all():
            bad = int(np.argmax(~valid))
            raise ValueError(
                f"Initial walker {bad} of {n_walkers} violates the "
                f"{desc.name!r} configuration constraint. Adjust the initial "
                f"configuration (e.g. start_species / start_config_file) or "
                f"relax the constraint before running."
            )


def _build_constraint_descriptors(
    root: RootSpec,
    symbol_map: dict[int, str] | None,
    surface: SurfaceGeometry | None = None,
) -> tuple[ConstraintDescriptor, ...]:
    """Build the constraint descriptors of a run, without checking walkers.

    In a slab run, pairwise constraints are made to see the fixed atoms too
    (:func:`~jaxrens.constraints.base.with_environment`), and the sampling
    region is added as a constraint of its own.
    """
    descriptors: tuple[ConstraintDescriptor, ...] = ()
    if root.constraints:
        if symbol_map is None:
            raise ValueError(
                "Configuration constraints require a resolved species map, "
                "but none is available for this init mode. This is a jaxrens "
                "limitation — please report it."
            )
        descriptors = tuple(
            c.to_descriptor(symbol_map=symbol_map) for c in root.constraints
        )
    if surface is not None:
        if surface.ghost_type is not None:
            descriptors = tuple(
                _exempt_ghosts(d, surface.ghost_type) for d in descriptors
            )
        descriptors = tuple(
            with_environment(d, surface.fixed_positions, surface.fixed_types)
            for d in descriptors
        ) + (
            region_descriptor(
                surface.normal, surface.period, surface.z_lo, surface.z_hi
            ),
        )
    return descriptors


def _exempt_ghosts(
    desc: ConstraintDescriptor, ghost_type: int
) -> ConstraintDescriptor:
    """Drop every distance floor involving the ghost species.

    Ghosts are an ideal gas: a floor on them would change the weight of
    each composition by an excluded volume and bias the result.
    """
    if desc.name != "minimum_distance":
        return desc
    from jaxrens.constraints.min_distance import min_distance_descriptor

    matrix = np.array(desc.build_kwargs["d_min_matrix"], dtype=np.float32)
    if ghost_type >= matrix.shape[0]:
        return desc
    matrix[ghost_type, :] = 0.0
    matrix[:, ghost_type] = 0.0
    return min_distance_descriptor(matrix, type_dependent=True)


def _resolve_constraints(
    root: RootSpec,
    resolved_init: ResolvedInit,
    surface: SurfaceGeometry | None = None,
) -> tuple[ConstraintDescriptor, ...]:
    """Build constraint descriptors from the config and validate initial state.

    Returns an empty tuple when no constraints are configured (the common
    case — zero overhead downstream).
    """
    descriptors = _build_constraint_descriptors(
        root, resolved_init.symbol_map, surface
    )
    if descriptors:
        _check_initial_constraints(descriptors, resolved_init)
    return descriptors


def _resolve_sheets(
    root: RootSpec, resolved_init: ResolvedInit
) -> SheetInfo | None:
    """Check the sheets of the starting walkers for the layered moves.

    Returns ``None`` when no layered move is configured, so other runs are
    unaffected.
    """
    hosts = {
        frozenset(m.host_species)
        for m in root.moves
        if isinstance(m, LayeredMoveSpec)
    }
    if not hosts:
        return None
    if len(hosts) > 1:
        raise ValueError(
            "layered moves disagree on host_species "
            f"{sorted(sorted(h) for h in hosts)}; they share one sheet_id "
            "state field, so they must use the same host."
        )
    (host,) = hosts
    symbol_map = resolved_init.symbol_map
    if symbol_map is None:
        raise ValueError(
            "layered moves require a resolved species map, but none is "
            "available for this init mode."
        )
    code_of = {sym: code for code, sym in symbol_map.items()}
    missing = sorted(host - set(code_of))
    if missing:
        raise ValueError(
            f"host_species {missing} not present in the system "
            f"(symbols: {sorted(code_of)})."
        )
    return check_sheets(
        resolved_init.initial_positions,
        resolved_init.initial_types,
        resolved_init.initial_cells,
        tuple(sorted(code_of[h] for h in host)),
    )


def _move_descriptor(
    m: Any,
    *,
    n_atoms: int,
    cell_cfg: CellSpec,
    symbol_map: dict[int, str] | None,
    sheets: SheetInfo | None,
    surface: SurfaceGeometry | None = None,
) -> MoveKernel:
    """Build one move's descriptor; only layered moves receive ``sheets``.

    Every move receives ``surface`` (``None`` outside slab runs); only the
    surface moves and GMC's wall reflection read it.
    """
    kwargs: dict[str, Any] = dict(
        n_atoms=n_atoms,
        cell_cfg=cell_cfg,
        symbol_map=symbol_map,
        surface=surface,
    )
    if isinstance(m, LayeredMoveSpec):
        kwargs["sheets"] = sheets
    return m.to_descriptor(**kwargs)


def _build_cells(
    init: InitSpec,
    n_live: int,
    shape_key: jax.Array,
    base_cell: jnp.ndarray,
    n_atoms: int,
    cell_cfg: CellSpec,
) -> jnp.ndarray:
    """Produce (n_live, 3, 3) cells from a base cell.

    If ``init.random_initialise_cell``, run cell_shape_walk per walker;
    otherwise broadcast ``base_cell`` across all walkers.
    """
    _CELL_SHAPE_EQUIL_STEPS = 50

    if init.cell_randomization_mode == "linear_1d":
        # 1-D embedding: the cell is diag(a, 1, 1), so det(cell) == a and the
        # standard NPT term P*V is the paper's P*a.  A 3-D shape walk would
        # destroy that structure on the first shear.  Draw one box length per
        # walker so the population starts spread out in a.
        a_lo = cell_cfg.effective_initial_min_volume_per_atom * n_atoms
        a_hi = cell_cfg.max_volume_per_atom * n_atoms
        logger.info(
            "[resolve] 1-D cell init: n_walkers=%d, a in [%.4g, %.4g]",
            n_live,
            a_lo,
            a_hi,
        )
        a = jax.random.uniform(
            shape_key, shape=(n_live,), minval=a_lo, maxval=a_hi
        )
        cells = jnp.broadcast_to(jnp.eye(3), (n_live, 3, 3))
        return cells.at[:, 0, 0].set(a)

    if init.random_initialise_cell:
        logger.info(
            "[resolve] cell-shape random walk: n_walkers=%d, n_steps=%d",
            n_live,
            _CELL_SHAPE_EQUIL_STEPS,
        )
        walker_shape_keys = jax.random.split(shape_key, n_live)

        def _walk_one(k):
            cell, _ = cell_shape_walk(
                key=k,
                cell=base_cell,
                n_steps=_CELL_SHAPE_EQUIL_STEPS,
                step_size_shear=0.05,
                step_size_stretch=0.05,
                min_aspect_ratio_val=cell_cfg.min_aspect_ratio,
                n_atoms=n_atoms,
                max_volume_per_atom=cell_cfg.max_volume_per_atom,
                min_volume_per_atom=cell_cfg.min_volume_per_atom,
            )
            return cell

        return jax.vmap(_walk_one)(walker_shape_keys)
    else:
        return jnp.broadcast_to(base_cell[None], (n_live, 3, 3))


def _describe_cell_violation(
    cell: jnp.ndarray,
    n_atoms: int,
    cell_cfg: CellSpec,
) -> str | None:
    """Return a human-readable reason why ``cell`` fails ``check_cell_shape``.

    Returns ``None`` if the cell satisfies all constraints. The checks mirror
    ``check_cell_shape`` exactly: min/max volume per atom and min aspect ratio.
    """
    volume = float(get_volume(cell))
    vol_per_atom = volume / n_atoms
    if vol_per_atom < cell_cfg.min_volume_per_atom:
        return (
            f"volume/atom = {vol_per_atom:.4f} A^3 is below "
            f"cell.min_volume_per_atom = {cell_cfg.min_volume_per_atom}"
        )
    if vol_per_atom > cell_cfg.max_volume_per_atom:
        return (
            f"volume/atom = {vol_per_atom:.4f} A^3 exceeds "
            f"cell.max_volume_per_atom = {cell_cfg.max_volume_per_atom}"
        )
    if cell_cfg.restrict_c_in_plane:
        if not bool(c_in_plane_reduced(cell)):
            return (
                "the in-plane part of c lies outside the Wigner-Seitz cell "
                "of (a, b), which cell.restrict_c_in_plane requires; use "
                "the equivalent cell with c replaced by c - p a - q b"
            )
        aspect = float(worst_tilt_aspect(cell))
        if aspect < cell_cfg.min_aspect_ratio:
            return (
                f"aspect ratio at the worst tilt of c = {aspect:.4f} is "
                f"below cell.min_aspect_ratio = {cell_cfg.min_aspect_ratio} "
                "(cell.restrict_c_in_plane)"
            )
        return None
    aspect = float(min_aspect_ratio(cell, jnp.asarray(volume)))
    if aspect < cell_cfg.min_aspect_ratio:
        return (
            f"min aspect ratio = {aspect:.4f} is below "
            f"cell.min_aspect_ratio = {cell_cfg.min_aspect_ratio}"
        )
    return None


def _validate_input_cell(
    cell: jnp.ndarray,
    n_atoms: int,
    cell_cfg: CellSpec,
    source: str,
) -> None:
    """Reject a user-provided base cell that already violates ``cell_cfg``.

    ``cell_shape_walk`` is volume-preserving, so a volume-violating input
    cannot be rescued by init-time equilibration — the failure would only
    surface later in ``_validate_cells`` with a misleading "Walker produced
    an invalid cell" message. Fail fast with a message pointing at the input.
    """
    reason = _describe_cell_violation(cell, n_atoms, cell_cfg)
    if reason is None:
        return
    raise RuntimeError(
        f"Input structure {source!r} has a cell that violates the configured "
        f"cell bounds: {reason}. Init-time cell_shape_walk is volume-preserving "
        f"and cannot fix volume violations; adjust the cell.* bounds in the "
        f"config or provide a structure whose cell satisfies them.\n"
        f"Cell:\n{cell}"
    )


def _check_per_move(root: RootSpec, move_descriptors) -> None:
    """Check ``adaptation.per_move`` against the moves of the run.

    A key that names no move is an error: it would otherwise be silently
    ignored (a typo, or a move renamed or removed).  An entry for a move
    that is never adapted (``adaptive=False``, a jump on a grid) has no
    effect and is reported with a warning.

    Raises:
        ValueError: If a ``per_move`` key matches no move name.
    """
    per_move = root.adaptation.per_move
    names = [d.name for d in move_descriptors]
    unknown = sorted(set(per_move) - set(names))
    if unknown:
        raise ValueError(
            f"adaptation.per_move has entries for {unknown}, which match no "
            f"move. The move names of this run are {names} (a move's "
            "name: if set, otherwise its automatic name)."
        )
    for d in move_descriptors:
        if not d.adaptive and d.name in per_move:
            logger.warning(
                "adaptation.per_move.%s has no effect: %s is not adapted "
                "(its acceptance is set by a discrete jump), so it keeps "
                "step_size as configured.",
                d.name,
                d.name,
            )


def _warn_if_lj_cutoff_unsafe(
    backend_spec: Any,
    cell_cfg: CellSpec,
    n_atoms: int,
) -> None:
    """Warn if the LJ cutoff cannot be honoured by the smallest legal cell.

    Triggers only for the LJ backend with a finite cutoff *and* periodic
    images in play. The smallest cell permitted by the prior is the one at
    ``min_volume_per_atom`` with the worst-case aspect ratio. For an
    isotropic cubic cell at that volume, the perpendicular distance equals
    the cube side; allowing the aspect ratio to drop to ``min_aspect_ratio``
    shrinks this proportionally. The MIC + image sum is correct iff
    ``perp · min(supercell_trafo) >= 2 · cutoff``.
    """
    if not isinstance(backend_spec, LJBackendSpec):
        return
    if not backend_spec.periodic:
        # No periodic images -- the cell only bounds where atoms are drawn
        # from, so the cutoff/cell-prior/supercell_trafo interaction this
        # check is about does not exist.  Without this the warning fired
        # (misleadingly) even for a cluster in vacuum.
        return
    if backend_spec.cutoff is None:
        return

    sc_min = min(backend_spec.supercell_trafo)
    if sc_min <= 0:
        return

    vmin = cell_cfg.min_volume_per_atom * n_atoms
    cubic_side = vmin ** (1.0 / 3.0)
    # Worst-case perpendicular distance under the prior: shrinks linearly
    # with min_aspect_ratio relative to the equal-axis cubic shape.
    worst_perp = cubic_side * cell_cfg.min_aspect_ratio
    required = 2.0 * backend_spec.cutoff

    if worst_perp * sc_min < required:
        logger.warning(
            "LJ cutoff vs cell-prior bounds: smallest legal cell has worst-case "
            "perpendicular distance %.4f A (n_atoms=%d, min_volume_per_atom=%.4f, "
            "min_aspect_ratio=%.4f); with supercell_trafo=%s the effective span "
            "is %.4f A, below the required 2 * cutoff = %.4f A. LJ energies will "
            "undercount neighbours on the tight end of the cell-prior range. "
            "Mitigate by raising cell.min_volume_per_atom, raising "
            "cell.min_aspect_ratio, lowering backend.cutoff, or bumping "
            "backend.supercell_trafo.",
            worst_perp,
            n_atoms,
            cell_cfg.min_volume_per_atom,
            cell_cfg.min_aspect_ratio,
            backend_spec.supercell_trafo,
            worst_perp * sc_min,
            required,
        )


def _validate_cells(
    cells: jnp.ndarray,
    n_atoms: int,
    cell_cfg: CellSpec,
) -> None:
    """Raise ``RuntimeError`` if any walker cell fails check_cell_shape."""
    n_live = cells.shape[0]
    for wi in range(n_live):
        reason = _describe_cell_violation(cells[wi], n_atoms, cell_cfg)
        if reason is not None:
            raise RuntimeError(
                f"Walker {wi} produced an invalid cell: {reason}.\n"
                f"Cell:\n{cells[wi]}"
            )


# Walkers per chunk in the resolver's initial neighbour-count and energy
# passes.  Mapping all walkers at once materialises every walker's
# neighbour/edge tensors together: ~37 GB for 1200 walkers x 136 atoms with
# MACE.  Chunking (``lax.map(batch_size=...)``, as in burn-in) bounds peak
# memory and gives identical results.
_INIT_EVAL_BATCH = 64


def _map_walkers(fn, *walker_arrays):
    """``fn`` over the leading walker axis, ``_INIT_EVAL_BATCH`` at a time."""
    return jax.lax.map(
        lambda args: fn(*args), walker_arrays, batch_size=_INIT_EVAL_BATCH
    )


def _compute_initial_energies(
    energy_backend: EnergyBackend,
    types: jnp.ndarray,
    batcher: BatchDescriptor,
    positions: jnp.ndarray,
    cells: jnp.ndarray,
    bucket: int,
    ensemble_params_batched: Any | None,
) -> jnp.ndarray:
    """Batched initial-energy evaluation at a fixed neighbor ``bucket``.

    Routes the per-replica energy compute through ``batcher.wrap_for_batch``
    (SingleRun / PmapVmapRuns) exactly like the surrounding finalize.

    ``ensemble_params_batched`` is an ensemble-agnostic pytree (e.g.
    ``{"pressure": (*prefix,), "chemical_potentials": (*prefix, n_species)}``)
    whose leaves carry one entry per replica along the batcher's
    ``shape_prefix`` axes.  ``jax.vmap``/``pmap`` map those leaves natively, so
    each replica's per-call ``ensemble_params`` dict flows through to the
    backend and its initial energy reflects that replica's own P·V and −μ·N
    terms.  When ``None`` (no ensemble corrections, or the SingleRun path
    where the backend already closes over its ensemble params) no
    ``ensemble_params`` kwarg is passed.

    ``bucket`` is the static neighbor-list size to compile at — ``0`` for
    backends without ``max_neighbors_for``, else the chosen starting bucket.
    """
    if ensemble_params_batched is None:

        def per_replica(pos_K, types_K, cells_K):
            return _map_walkers(
                lambda p, t, c: energy_backend(p, t, c, bucket).energy,
                pos_K,
                types_K,
                cells_K,
            )

        return batcher.wrap_for_batch(per_replica)(positions, types, cells)

    def per_replica_ep(pos_K, types_K, cells_K, ep):
        return _map_walkers(
            lambda p, t, c: energy_backend(
                p,
                t,
                c,
                bucket,
                ensemble_params=ep,
            )[0],
            pos_K,
            types_K,
            cells_K,
        )

    return batcher.wrap_for_batch(per_replica_ep)(
        positions, types, cells, ensemble_params_batched
    )


def _stack_ensemble_params(
    params_per_run: tuple[dict, ...] | list[dict],
    keys: tuple[str, ...],
    shape_prefix: tuple[int, ...],
) -> dict | None:
    """Stack per-replica ensemble-param dicts into one batched pytree.

    For each key in ``keys`` present in *every* replica dict, stacks the
    per-replica values along a new leading axis and reshapes to
    ``shape_prefix + leaf_shape`` so the leaves align with the batcher's
    replica axes.  Returns ``None`` if no key qualifies (no ensemble
    corrections to thread).

    Only energy-relevant keys should be passed in ``keys`` — these are the
    same per-replica dicts the runtime NS loop hands to its ``EnsembleTerm``
    via ``ensemble_params_per_run``, so resolved initial energies match the
    runtime by construction.
    """
    batched: dict = {}
    for k in keys:
        if all(k in p for p in params_per_run):
            stacked = jnp.stack(
                [jnp.asarray(p[k]) for p in params_per_run], axis=0
            )
            batched[k] = stacked.reshape(shape_prefix + stacked.shape[1:])
    return batched or None


def _finalise_initial_energies_and_counts(
    energy_backend: EnergyBackend | None,
    positions: jnp.ndarray,
    types: jnp.ndarray,
    cells: jnp.ndarray,
    batcher: BatchDescriptor | None = None,
    ladder: tuple[int, ...] | None = None,
    offset: int = 0,
    ensemble_params_batched: Any | None = None,
) -> tuple[jnp.ndarray | None, jnp.ndarray | None]:
    """Compute per-walker initial ``(energies, max_neighbor_counts)``.

    Dispatch is routed through ``batcher.wrap_for_batch`` so the
    compute uses ``jax.jit`` / ``jax.jit(vmap)`` / ``jax.jit(shard_map(vmap))``
    appropriate for the call site:

    * SingleRun path (``_resolve_single_replica``) → ``SingleRun()``
      (default).  ``positions`` shape ``(K, N, 3)``, ``cells``
      ``(K, 3, 3)``.
    * Multi-replica path (``_resolve_multi_replica``) →
      ``PmapVmapRuns(G, P)`` (the same ``batcher`` instance stored on
      ``ResolvedConfig.batcher``).  ``positions`` shape
      ``(G, P, K, N, 3)``, ``cells`` ``(G, P, K, 3, 3)``.  Energy
      compile happens in parallel across G GPUs and at the same shape
      burn-in + NS step use, so all three stages share one JIT cache
      slot.

    For backends that expose ``max_neighbors_for`` (MACE, NeuralIL),
    per-walker neighbor counts are computed geometry-only.  The energy
    compile is then sized to the bucket
    ``_choose_starting_bucket(counts, ladder, offset)`` so the resolver
    and ``cli/run.py``'s starting-bucket choice agree.  When
    ``ladder``/``offset`` are not supplied, the legacy
    ``int(jnp.max(counts))`` fallback is used.

    For backends without ``max_neighbors_for`` (LJ, toy, jax-md), the
    bucket is irrelevant and ``max_neighbors=0`` is passed through;
    ``counts`` is returned as ``None``.

    ``types`` (shape ``(K, N)`` per replica) is vmap-axis aligned with
    ``positions`` / ``cells``: the per-replica function maps it over the
    walker axis alongside them. Fixed-composition runs carry the same
    row for every walker (the broadcast in ``_resolve_init_*``), but the
    per-walker axis is still present so composition-changing ensembles
    (semi-grand / alchemical) fit the same contract.

    ``ensemble_params_batched`` is an ensemble-agnostic pytree (leaves
    shaped ``batcher.shape_prefix + leaf_shape``) carrying per-replica
    ensemble params — ``pressure`` for NPT, ``chemical_potentials`` for
    semi-grand μPT, or both.  When supplied with a Hamiltonian carrying an
    ``EnsembleTerm``, each replica's initial energy reflects its own P·V and
    −μ·N terms, matching the runtime NS loop by construction — even though
    a single Hamiltonian handles all replicas in the consolidated
    finalize.  When ``None``, no ensemble correction is threaded (the
    backend's own closured params are used, as on the SingleRun path).

    Returns ``(energies, counts)``; either or both may be ``None``.
    """
    if energy_backend is None:
        return None, None

    if batcher is None:
        batcher = SingleRun()

    backend_label = type(energy_backend).__name__
    shape_prefix = batcher.shape_prefix
    n_walkers_total = (
        int(np.prod(positions.shape[: len(shape_prefix) + 1]))
        if len(shape_prefix) > 0
        else positions.shape[0]
    )
    n_atoms = positions.shape[-2]

    model = unwrap_model(energy_backend)
    if hasattr(model, "max_neighbors_for"):
        logger.info(
            "[resolve] computing per-walker initial neighbor counts and energies "
            "(%s, n_walkers*n_runs=%d, n_atoms=%d, batcher=%s)",
            backend_label,
            n_walkers_total,
            n_atoms,
            type(batcher).__name__,
        )

        def per_replica_counts(pos_K, cells_K):
            return _map_walkers(model.max_neighbors_for, pos_K, cells_K)

        batched_counts = batcher.wrap_for_batch(per_replica_counts)
        counts = batched_counts(positions, cells)

        if ladder is not None:
            init_bucket = _choose_starting_bucket(
                counts, tuple(ladder), int(offset)
            )
        else:
            init_bucket = int(jnp.max(counts))

        logger.info(
            "[resolve] initial neighbor counts: max=%d → init bucket=%d; "
            "evaluating backend energies",
            int(jnp.max(counts)),
            init_bucket,
        )

        energies = _compute_initial_energies(
            energy_backend,
            types,
            batcher,
            positions,
            cells,
            init_bucket,
            ensemble_params_batched,
        )
        return energies, counts

    logger.info(
        "[resolve] computing initial energies (%s, n_walkers*n_runs=%d, n_atoms=%d, "
        "batcher=%s)",
        backend_label,
        n_walkers_total,
        n_atoms,
        type(batcher).__name__,
    )

    energies = _compute_initial_energies(
        energy_backend,
        types,
        batcher,
        positions,
        cells,
        0,
        ensemble_params_batched,
    )
    return energies, None


def _sample_per_walker_positions(
    init: InitSpec,
    n_live: int,
    pos_key: jax.Array,
    initial_cells: jnp.ndarray,
    initial_types: jnp.ndarray,
    n_atoms: int,
    energy_backend: EnergyBackend | None,
) -> jnp.ndarray:
    """Sample per-walker positions via grid or rejection.

    Returns only positions of shape ``(n_live, n_atoms, 3)``.  Energies
    are recomputed downstream in
    ``_finalise_initial_energies_and_counts`` at the right bucket size,
    so this function does not return them.  For rejection mode the
    energy is consumed internally by
    ``rejection_sample_positions``'s ceiling check; for grid mode no
    energy evaluation is needed at all.
    """
    logger.info(
        "[resolve] sampling per-walker positions: n_walkers=%d, n_atoms=%d, "
        "mode=%s, max_tries=%d",
        n_live,
        n_atoms,
        init.pos_randomization_mode,
        init.random_init_max_n_tries,
    )
    start_energy_ceiling = init.start_energy_ceiling_per_atom * n_atoms
    walker_pos_keys = jax.random.split(pos_key, n_live)
    positions_list = []

    for wi in range(n_live):
        w_cell = initial_cells[wi]

        if init.pos_randomization_mode == "grid":
            pos = grid_positions_in_cell(
                walker_pos_keys[wi], w_cell, n_atoms, init.grid_distance
            )
            positions_list.append(pos)
        else:
            pos, _ = rejection_sample_positions(
                walker_pos_keys[wi],
                cell=w_cell,
                types=initial_types,
                n_atoms=n_atoms,
                energy_fn=energy_backend
                if energy_backend is not None
                else _null_energy_fn,
                start_energy_ceiling=start_energy_ceiling,
                min_distance=init.init_distance_criterion,
                max_tries=init.random_init_max_n_tries,
                mode="uniform",
                grid_distance=init.grid_distance,
            )
            positions_list.append(pos)

    return jnp.stack(positions_list, axis=0)


def _backend_z_table(energy_backend: EnergyBackend | None) -> list[int] | None:
    """Return the model's species table (index -> Z), or ``None`` if it has none.

    Model-based backends (MACE, NeuralIL, nequix, jax-md) expose an
    ``atomic_numbers`` attribute that defines the order the model expects
    species indices in (one-hot over the z-table).  Backends without one (LJ,
    toy) accept arbitrary contiguous type indices.
    """
    model = (
        unwrap_model(energy_backend) if energy_backend is not None else None
    )
    if model is None or not hasattr(model, "atomic_numbers"):
        return None
    try:
        return [int(z) for z in model.atomic_numbers]
    except (TypeError, ValueError):
        return None


def _z_to_backend_index(
    zs: list[int], backend_table: list[int], source: object
) -> dict[int, int]:
    """Map each atomic number in ``zs`` to its index in the model's z-table."""
    missing = sorted(z for z in set(zs) if z not in backend_table)
    if missing:
        raise ValueError(
            f"{source} references atomic numbers {missing} not in the "
            f"backend z-table (atomic_numbers length {len(backend_table)})."
        )
    return {z: backend_table.index(z) for z in zs}


def _remap_types_to_backend(
    types: jnp.ndarray,
    symbol_map: dict[int, str],
    energy_backend: EnergyBackend | None,
    source: object,
) -> tuple[jnp.ndarray, dict[int, str]]:
    """Re-index file-loaded species into the backend's z-table.

    Structure / walker-set loaders are backend-agnostic: they number species
    0, 1, ... in order of first appearance.  A model with a z-table expects
    the index of each element in that table instead (e.g. Si -> 14 for an
    89-element foundation model, not 0 = H).  This mirrors the
    ``start_species`` mapping.  Backends without a z-table get the loader's
    indices unchanged.

    Returns:
        ``(types, symbol_map)`` in backend index space.
    """
    backend_table = _backend_z_table(energy_backend)
    if backend_table is None:
        return types, symbol_map

    from ase.data import atomic_numbers as symbol_to_z

    unknown = sorted(s for s in symbol_map.values() if s not in symbol_to_z)
    if unknown:
        raise ValueError(
            f"{source}: species labels {unknown} are not element symbols, so "
            f"they cannot be mapped onto the model's z-table. Store element "
            f"symbols in the file (for HDF5, a 'symbol_map' attribute)."
        )
    old_to_z = {idx: symbol_to_z[sym] for idx, sym in symbol_map.items()}
    z_to_idx = _z_to_backend_index(
        list(old_to_z.values()), backend_table, source
    )

    lut = np.zeros(max(old_to_z) + 1, dtype=np.int32)
    for old, z in old_to_z.items():
        lut[old] = z_to_idx[z]
    new_types = jnp.asarray(lut[np.asarray(types)], dtype=jnp.int32)
    new_symbol_map = {
        z_to_idx[z]: symbol_map[old] for old, z in old_to_z.items()
    }
    return new_types, new_symbol_map


def _resolve_init_walker_set(
    init: InitSpec,
    cell_cfg: CellSpec,
    n_live: int,
    energy_backend: EnergyBackend | None = None,
) -> ResolvedInit:
    """Mode C: load a pre-computed set of N walker configurations from disk.

    Returns structural-init only.  ``initial_energies`` and
    ``initial_max_neighbor_counts`` are left as ``None``; the caller
    (``_resolve_single_replica`` / ``_resolve_multi_replica``) finalises them once.
    """
    logger.info(
        "[resolve] init mode C: loading walker set from %s (n_live=%d)",
        init.start_walker_set,
        n_live,
    )
    if init.random_initialise_pos or init.random_initialise_cell:
        logger.warning(
            "start_walker_set: ignoring random_initialise_pos/cell=True. "
            "Walker-set files are taken verbatim; no randomization applied."
        )

    walker_set = load_walker_set(Path(init.start_walker_set), n_live)
    n_atoms = walker_set.types.shape[1]
    types, symbol_map = _remap_types_to_backend(
        walker_set.types,
        walker_set.symbol_map,
        energy_backend,
        init.start_walker_set,
    )

    _validate_cells(walker_set.cells, n_atoms, cell_cfg)

    return ResolvedInit(
        initial_positions=walker_set.positions,
        initial_types=types,
        initial_cells=walker_set.cells,
        initial_energies=None,
        initial_max_neighbor_counts=None,
        symbol_map=symbol_map,
    )


def _resolve_init_restart(
    init: InitSpec,
    cell_cfg: CellSpec,
    n_live: int,
    validate_cells: bool = True,
) -> ResolvedInit:
    """Mode D: resume an NS run from a checkpoint file (restart_file).

    Returns structural-init only.  ``initial_energies`` and
    ``initial_max_neighbor_counts`` are left as ``None``; the caller
    (``_resolve_single_replica`` / ``_resolve_multi_replica``) finalises them once.
    """
    logger.info(
        "[resolve] init mode D: restarting from checkpoint %s (n_live=%d)",
        init.restart_file,
        n_live,
    )
    if init.random_initialise_pos or init.random_initialise_cell:
        logger.warning(
            "restart_file: ignoring random_initialise_pos/cell=True. "
            "Checkpoint files are taken verbatim; no randomization applied."
        )

    walker_set, restart_bundle = load_restart(Path(init.restart_file))
    n_atoms = walker_set.types.shape[1]

    if validate_cells:
        _validate_cells(walker_set.cells, n_atoms, cell_cfg)

    return ResolvedInit(
        initial_positions=walker_set.positions,
        initial_types=walker_set.types,
        initial_cells=walker_set.cells,
        initial_energies=None,
        initial_max_neighbor_counts=None,
        symbol_map=walker_set.symbol_map,
        restart_state=restart_bundle,
    )


def _resolve_init(
    init: InitSpec,
    n_live: int,
    seed: int,
    energy_backend: EnergyBackend | None = None,
    cell_cfg: CellSpec | None = None,
    surface: SurfaceGeometry | None = None,
    init_valid_fn: Any = None,
    composition: Any = None,
) -> ResolvedInit:
    """Resolve an ``InitSpec`` into concrete initial-state arrays.

    Supports ``start_species`` (Mode A), ``start_config_file`` (Mode B),
    ``start_walker_set`` (Mode C), and ``restart_file`` (Mode D).

    Returns structural-init only — ``initial_energies`` and
    ``initial_max_neighbor_counts`` are left as ``None`` on the returned
    ``ResolvedInit``.  The caller (``_resolve_single_replica`` or
    ``_resolve_multi_replica``) performs a single consolidated finalize via
    ``_finalise_initial_energies_and_counts`` after this returns.

    Args:
        init: Validated ``InitSpec``.
        n_live: Number of live walkers (from ``NSConfig.n_live``).
        seed: PRNG seed.
        energy_backend: Backend used by rejection-mode position placement
            (mode A / mode B) for the internal ceiling check.  Not used
            for energy finalize — that is the caller's responsibility.
        cell_cfg: ``CellSpec`` carrying cell-geometry constraints.  When
            ``None`` a default ``CellSpec()`` is used.
        surface: Slab geometry for a ``surface:`` run.  The cell is the
            slab's, and mobile atoms are drawn in the sampling region.
            Only modes A (start_species) and D (restart) support it.
        init_valid_fn: Extra predicate a slab run's initial walkers must
            satisfy (the run's constraints, seeing the fixed atoms).
        composition: Slab runs only: per-type-code atom counts to draw the
            walkers with, instead of ``start_species`` (an XRENS replica's
            target composition).

    Returns:
        ``ResolvedInit`` with positions / types / cells / symbol_map /
        (optionally) ``restart_state`` populated; energies and neighbor
        counts left as ``None``.
    """
    if cell_cfg is None:
        cell_cfg = CellSpec()

    if init.restart_file is not None:
        if surface is not None:
            raise ValueError(
                "Slab-run restarts are resolved by _resolve_surface; this is "
                "a jaxrens bug."
            )
        return _resolve_init_restart(init, cell_cfg, n_live)

    if surface is not None and init.start_species is None:
        raise ValueError(
            "A slab run takes its mobile atoms from init.start_species or "
            "init.restart_file."
        )

    if init.start_walker_set is not None:
        return _resolve_init_walker_set(init, cell_cfg, n_live, energy_backend)

    if init.start_config_file is not None:
        return _resolve_init_config_file(
            init,
            n_live,
            seed,
            energy_backend,
            cell_cfg,
        )

    assert init.start_species is not None
    return _resolve_init_species(
        init,
        n_live,
        seed,
        energy_backend,
        cell_cfg,
        surface=surface,
        init_valid_fn=init_valid_fn,
        composition=composition,
    )


def _resolve_init_species(
    init: InitSpec,
    n_live: int,
    seed: int,
    energy_backend: EnergyBackend | None,
    cell_cfg: CellSpec,
    surface: SurfaceGeometry | None = None,
    init_valid_fn: Any = None,
    composition: Any = None,
) -> ResolvedInit:
    """Mode A: initialise from a species string (start_species).

    Returns structural-init only.  ``initial_energies`` and
    ``initial_max_neighbor_counts`` are left as ``None``; the caller
    finalises them once.  ``energy_backend`` is still required for the
    rejection-mode ceiling check inside ``_sample_per_walker_positions``.
    """
    species_counts = init.parsed_species()
    assert species_counts is not None
    logger.info(
        "[resolve] init mode A: start_species=%r (n_live=%d, seed=%d)",
        init.start_species,
        n_live,
        seed,
    )

    types_list: list[int] = []
    for z, count in sorted(species_counts.items()):
        types_list.extend([z] * count)
    n_atoms = len(types_list)

    from ase.data import chemical_symbols

    # A slab run's fixed atoms share the type-code space, so their elements
    # take part in the numbering (and in ``symbol_map``) even when no mobile
    # atom has them.
    extra_z = _surface_atomic_numbers(surface)
    unique_z = sorted(set(types_list) | set(extra_z))
    z_to_idx = _species_index_map(unique_z, energy_backend)

    type_indices = [z_to_idx[z] for z in types_list]
    initial_types = jnp.array(type_indices, dtype=jnp.int32)

    symbol_map: dict[int, str] = {
        z_to_idx[z]: chemical_symbols[z] for z in unique_z
    }

    key = jax.random.key(seed)
    key, vol_key, shape_key, pos_key = jax.random.split(key, 4)

    if surface is not None and composition is not None:
        # XRENS replica: draw this replica's walkers at its own target
        # composition (one column per type code), not at start_species.
        comp = [int(c) for c in np.asarray(composition)]
        if sum(comp) != n_atoms:
            raise ValueError(
                f"composition target {comp} has {sum(comp)} atoms, but "
                f"init.start_species has {n_atoms}; they must agree."
            )
        initial_types = jnp.asarray(
            np.repeat(np.arange(len(comp), dtype=np.int32), comp)
        )

    if surface is not None:
        initial_positions = _sample_surface_positions(
            init,
            n_live,
            pos_key,
            surface,
            initial_types,
            energy_backend,
            init_valid_fn,
        )
        return ResolvedInit(
            initial_positions=initial_positions,
            initial_types=jnp.broadcast_to(
                initial_types[None], (n_live, n_atoms)
            ),
            initial_cells=jnp.broadcast_to(
                jnp.asarray(surface.cell)[None], (n_live, 3, 3)
            ),
            initial_energies=None,
            initial_max_neighbor_counts=None,
            symbol_map=symbol_map,
        )

    lc = float(
        sample_initial_volume(
            vol_key,
            n_atoms=n_atoms,
            max_volume_per_atom=cell_cfg.max_volume_per_atom,
            flat_V_prior=cell_cfg.flat_V_prior,
            min_volume_per_atom=cell_cfg.effective_initial_min_volume_per_atom,
        )
    )
    cubic_cell = jnp.eye(3, dtype=jnp.float32) * lc

    initial_cells = _build_cells(
        init, n_live, shape_key, cubic_cell, n_atoms, cell_cfg
    )
    _validate_cells(initial_cells, n_atoms, cell_cfg)

    if init.pos_autoscale_cells:
        logger.warning(
            "pos_autoscale_cells=True is set but not yet implemented. "
            "The cell will not be scaled to guarantee minimum atom distances. "
            "Rejection sampling may fail if the cell is too small."
        )

    if not init.random_initialise_pos:
        logger.warning(
            "random_initialise_pos=False: all %d walkers start from identical "
            "positions.  This introduces strong correlations across walkers and "
            "may degrade nested sampling evidence accuracy.",
            n_live,
        )
        single_key, _ = jax.random.split(pos_key)
        single_cell = initial_cells[0]
        if init.pos_randomization_mode == "grid":
            single_pos = grid_positions_in_cell(
                single_key, single_cell, n_atoms, init.grid_distance
            )
        else:
            single_pos = uniform_positions_in_cell(
                single_key, single_cell, n_atoms
            )
        initial_positions = jnp.broadcast_to(
            single_pos[None], (n_live, n_atoms, 3)
        )
    else:
        initial_positions = _sample_per_walker_positions(
            init,
            n_live,
            pos_key,
            initial_cells,
            initial_types,
            n_atoms,
            energy_backend,
        )

    initial_types_broadcast = jnp.broadcast_to(
        initial_types[None], (n_live, n_atoms)
    )

    # Energies and neighbor counts are computed once at the correct
    # bucket size by the caller via ``_finalise_initial_energies_and_counts``
    # — this helper returns structural-init only.
    return ResolvedInit(
        initial_positions=initial_positions,
        initial_types=initial_types_broadcast,
        initial_cells=initial_cells,
        initial_energies=None,
        initial_max_neighbor_counts=None,
        symbol_map=symbol_map,
    )


def _resolve_init_config_file(
    init: InitSpec,
    n_live: int,
    seed: int,
    energy_backend: EnergyBackend | None,
    cell_cfg: CellSpec,
) -> ResolvedInit:
    """Mode B: initialise from a founder structure file (start_config_file).

    Returns structural-init only.  ``initial_energies`` and
    ``initial_max_neighbor_counts`` are left as ``None``; the caller
    finalises them once.  ``energy_backend`` is still required for the
    rejection-mode ceiling check inside ``_sample_per_walker_positions``.
    """
    logger.info(
        "[resolve] init mode B: loading structure from %s (n_live=%d, seed=%d)",
        init.start_config_file,
        n_live,
        seed,
    )
    positions_single, types_single, cell_single, symbol_map = load_structure(
        init.start_config_file
    )
    types_single, symbol_map = _remap_types_to_backend(
        types_single, symbol_map, energy_backend, init.start_config_file
    )
    n_atoms = positions_single.shape[0]

    _validate_input_cell(
        cell_single, n_atoms, cell_cfg, init.start_config_file
    )

    key = jax.random.key(seed)
    key, shape_key, pos_key = jax.random.split(key, 3)

    initial_cells = _build_cells(
        init, n_live, shape_key, cell_single, n_atoms, cell_cfg
    )
    _validate_cells(initial_cells, n_atoms, cell_cfg)

    if not init.random_initialise_pos:
        logger.warning(
            "start_config_file with random_initialise_pos=False: all %d walkers "
            "start with identical positions. They are fully correlated; enable "
            "burn-in (InitialWalkSpec.n_walks > 0) or set random_initialise_pos=True.",
            n_live,
        )
        initial_positions = jnp.broadcast_to(
            positions_single[None], (n_live, n_atoms, 3)
        )
    else:
        initial_positions = _sample_per_walker_positions(
            init,
            n_live,
            pos_key,
            initial_cells,
            types_single,
            n_atoms,
            energy_backend,
        )

    initial_types_broadcast = jnp.broadcast_to(
        types_single[None], (n_live, n_atoms)
    )

    return ResolvedInit(
        initial_positions=initial_positions,
        initial_types=initial_types_broadcast,
        initial_cells=initial_cells,
        initial_energies=None,
        initial_max_neighbor_counts=None,
        symbol_map=symbol_map,
    )


# ---------------------------------------------------------------------------
# Slab (surface:) runs
# ---------------------------------------------------------------------------


def _species_index_map(
    unique_z: list[int], energy_backend: EnergyBackend | None
) -> dict[int, int]:
    """Map atomic numbers to type codes.

    Model backends with a z-table use each element's index in it.  Backends
    without one (LJ, toy) get contiguous 0-based codes over the sorted
    atomic numbers.
    """
    backend_table = _backend_z_table(energy_backend)
    if backend_table is not None:
        return _z_to_backend_index(unique_z, backend_table, "start_species")
    return {z: i for i, z in enumerate(sorted(unique_z))}


def _surface_atomic_numbers(surface: SurfaceGeometry | None) -> list[int]:
    if surface is None:
        return []
    from ase.data import atomic_numbers

    return sorted({atomic_numbers[s] for s in surface.fixed_symbols})


def _check_surface_cells(
    cells: Any, surface: SurfaceGeometry, source: object
) -> None:
    """Every walker of a slab run must carry the slab's (fixed) cell."""
    cells = np.asarray(cells).reshape(-1, 3, 3)
    if not np.allclose(cells, np.asarray(surface.cell)[None], atol=1e-4):
        raise ValueError(
            f"{source}: walker cells differ from the cell of "
            "surface.slab_file.  A slab run keeps the cell fixed, so the "
            "checkpoint and the slab file must belong to the same setup."
        )


def _sample_surface_positions(
    init: InitSpec,
    n_live: int,
    pos_key: jax.Array,
    surface: SurfaceGeometry,
    types: jnp.ndarray,
    energy_backend: EnergyBackend | None,
    valid_fn: Any,
) -> jnp.ndarray:
    """Draw every walker's mobile atoms as an ideal gas in the region.

    Each walker is drawn uniformly over the sampling region and redrawn
    until it passes the energy ceiling, ``init.init_distance_criterion``
    (among mobile atoms and between mobile and fixed atoms) and the run's
    constraints.  Whole-configuration rejection keeps the draw exactly
    uniform over the allowed region; placing atoms one at a time would not.
    ``init.pos_randomization_mode`` and ``random_initialise_pos`` do not
    apply to slab runs.
    """
    n_atoms = int(types.shape[0])
    cell = jnp.asarray(surface.cell)
    a, b = surface.cell[0], surface.cell[1]
    d_init = float(init.init_distance_criterion)
    logger.info(
        "[resolve] slab run: drawing %d walkers x %d mobile atoms in the "
        "region %.3f <= z <= %.3f A (max_tries=%d)",
        n_live,
        n_atoms,
        surface.z_lo,
        surface.z_hi,
        init.random_init_max_n_tries,
    )

    def draw(key):
        return uniform_in_region(
            key, n_atoms, a, b, surface.normal, surface.z_lo, surface.z_hi
        )

    fixed = jnp.asarray(surface.fixed_positions)
    ghost = surface.ghost_type

    # Real atoms only: ghosts are an ideal gas and may sit anywhere.
    def check(positions, types_, cell_):
        ok = (
            min_real_distance(positions, types_, fixed, cell_, ghost) >= d_init
        )
        if valid_fn is not None:
            ok = ok & jnp.asarray(valid_fn(positions, types_, cell_), bool)
        return ok

    if init.start_energy_ceiling_per_atom >= _NO_ENERGY_CEILING:
        # No energy ceiling to apply: the acceptance test is purely
        # geometric, so check large batches of candidates in one compiled
        # call instead of one candidate (and one backend call) at a time.
        return _draw_surface_batched(
            init, n_live, pos_key, cell, types, draw, check
        )

    keys = jax.random.split(pos_key, n_live)
    out = []
    for wi in range(n_live):
        pos, _ = rejection_sample_positions(
            keys[wi],
            cell=cell,
            types=types,
            n_atoms=n_atoms,
            energy_fn=(
                energy_backend
                if energy_backend is not None
                else _null_energy_fn
            ),
            start_energy_ceiling=init.start_energy_ceiling_per_atom * n_atoms,
            min_distance=0.0,  # checked in ``check``, ghost-aware
            max_tries=init.random_init_max_n_tries,
            mode="uniform",
            grid_distance=init.grid_distance,
            draw_fn=draw,
            valid_fn=check,
        )
        out.append(pos)
    return jnp.stack(out, axis=0)


# ``init.start_energy_ceiling_per_atom`` at or above this is "no ceiling"
# (the schema default is 1e9): slab runs then skip the per-candidate energy.
_NO_ENERGY_CEILING = 1e8
_DRAW_BATCH = 4096


def _draw_surface_batched(
    init: InitSpec,
    n_live: int,
    key: jax.Array,
    cell: jnp.ndarray,
    types: jnp.ndarray,
    draw: Any,
    check: Any,
) -> jnp.ndarray:
    """Rejection-sample ``n_live`` walkers, ``_DRAW_BATCH`` candidates a call.

    Each candidate is an independent uniform draw over the region and is
    kept iff ``check`` accepts it, so the accepted walkers are exactly
    uniform over the allowed region, as with the one-at-a-time sampler.
    The budget is ``init.random_init_max_n_tries`` candidates per walker.
    """
    draw_b = jax.jit(jax.vmap(draw))
    check_b = jax.jit(jax.vmap(check, in_axes=(0, None, None)))
    budget = int(init.random_init_max_n_tries) * n_live
    accepted: list[np.ndarray] = []
    n_ok = n_tried = 0
    while n_ok < n_live and n_tried < budget:
        key, sub = jax.random.split(key)
        cand = draw_b(jax.random.split(sub, _DRAW_BATCH))
        ok = np.asarray(check_b(cand, types, cell))
        if ok.any():
            accepted.append(np.asarray(cand)[ok])
            n_ok += int(ok.sum())
        n_tried += _DRAW_BATCH
    rate = n_ok / max(n_tried, 1)
    logger.info(
        "[resolve] slab run: %d of %d candidate walkers accepted (%.3g%%)",
        n_ok,
        n_tried,
        100.0 * rate,
    )
    if n_ok < n_live:
        raise RuntimeError(
            f"Drew only {n_ok} of {n_live} initial walkers in {n_tried} "
            f"candidates (acceptance {100.0 * rate:.3g}%).  Raise "
            "init.random_init_max_n_tries (candidates per walker), relax "
            "the minimum_distance floors / init_distance_criterion, or "
            "enlarge surface.region_height."
        )
    return jnp.asarray(np.concatenate(accepted)[:n_live])


def _slab_reference_energy(
    backend: EnergyBackend,
    surface: SurfaceGeometry,
    ladder: tuple[int, ...],
    offset: int,
) -> float:
    """Energy of the bare slab, used as the zero of a slab run's energies."""
    pos = jnp.asarray(surface.fixed_positions)
    types = jnp.asarray(surface.fixed_types)
    cell = jnp.asarray(surface.cell)
    model = unwrap_model(backend)
    bucket = 0
    if hasattr(model, "max_neighbors_for"):
        count = jnp.atleast_1d(model.max_neighbors_for(pos, cell))
        bucket = _choose_starting_bucket(count, tuple(ladder), int(offset))
    energy = jax.jit(lambda p, t, c: backend(p, t, c, bucket).energy)(
        pos, types, cell
    )
    e_ref = float(energy)
    if not np.isfinite(e_ref):
        raise ValueError(
            f"The bare slab of surface.slab_file has energy {e_ref}; check "
            "the slab geometry and the backend."
        )
    return e_ref


def _slab_structure(root: RootSpec):
    """``(positions, symbols, cell)`` of ``surface.slab_file``."""
    spec = root.surface
    assert spec is not None
    slab_pos, slab_types, slab_cell, slab_map = load_structure(spec.slab_file)
    slab_symbols = tuple(slab_map[int(t)] for t in np.asarray(slab_types))
    return np.asarray(slab_pos), slab_symbols, np.asarray(slab_cell)


def _surface_species_map(
    root: RootSpec, base_backend: EnergyBackend
) -> dict[int, str]:
    """Species map of a fresh slab run: mobile species plus slab elements.

    Numbered as mode A numbers ``init.start_species`` (z-table index for
    model backends, contiguous codes over the sorted atomic numbers
    otherwise), so the slab and the walkers share one type-code space.
    """
    from ase.data import atomic_numbers, chemical_symbols

    _, slab_symbols, _ = _slab_structure(root)
    species = root.init.parsed_species()
    assert species is not None
    unique_z = sorted(set(species) | {atomic_numbers[s] for s in slab_symbols})
    z_to_idx = _species_index_map(unique_z, base_backend)
    return {z_to_idx[z]: chemical_symbols[z] for z in unique_z}


def _check_species_columns(root: RootSpec, symbol_map: dict[int, str]) -> None:
    """Composition / mu vectors are indexed by type code; check their width.

    XRENS targets and chemical potentials have one column per type code
    ``0 .. n-1``.  In a slab run the species map also holds the slab's
    elements, so the columns are spelled out in the error and the log.
    """
    codes = sorted(symbol_map)
    columns = ", ".join(f"{c}={symbol_map[c]}" for c in codes)
    has_columns = (
        root.inter_re is not None
        and root.inter_re.flavor in ("xrens", "semi_grand")
    ) or isinstance(root.ensemble, SemiGrandEnsembleSpec)
    if not has_columns:
        return
    if codes != list(range(len(codes))):
        raise ValueError(
            "Slab runs with per-species compositions or chemical potentials "
            "need contiguous type codes 0..n-1, but this backend numbers the "
            f"species {columns} (z-table indices).  Use a backend without a "
            "z-table (e.g. lj) for now."
        )
    widths = []
    ir = root.inter_re
    if ir is not None and ir.flavor == "xrens" and ir.composition_targets:
        widths.append(
            ("inter_re.composition_targets", len(ir.composition_targets[0]))
        )
    if ir is not None and ir.flavor == "semi_grand" and ir.chemical_potentials:
        widths.append(
            ("inter_re.chemical_potentials", len(ir.chemical_potentials[0]))
        )
    if isinstance(root.ensemble, SemiGrandEnsembleSpec):
        mu = root.ensemble._mu_list()
        widths.append(("ensemble.chemical_potentials", len(mu[0])))
    for name, width in widths:
        if width != len(codes):
            raise ValueError(
                f"{name} has {width} column(s), but the run has {len(codes)} "
                f"species (columns by type code: {columns}).  In a slab run "
                "the slab's elements count too."
            )
    if widths:
        logger.info(
            "[resolve] slab run: composition / mu columns by type code: %s",
            columns,
        )


def _check_ghosts_do_not_interact(
    backend: FrozenEnvironment,
    surface: SurfaceGeometry,
    symbol_map: dict[int, str],
) -> None:
    """Verify numerically that the backend ignores the ghost species.

    Places ghosts on top of a slab atom, on top of each other and next to a
    real mobile atom; every energy must equal the energy without them.  A
    backend that lets ghosts interact would silently bias every coverage.
    """
    g = surface.ghost_type
    assert g is not None
    n = jnp.asarray(surface.normal, jnp.float32)
    top_atom = jnp.asarray(
        surface.fixed_positions[
            int(np.argmax(surface.fixed_positions @ surface.normal))
        ]
    )
    near_slab = top_atom + 0.5 * n
    mid = top_atom + 0.5 * (surface.z_hi - surface.z_lo) * n
    cell = jnp.asarray(surface.cell)
    real = [c for c in sorted(symbol_map) if c != g]

    def energy(pos, types):
        pos = jnp.asarray(pos, jnp.float32)
        types = jnp.asarray(types, jnp.int32)
        model = unwrap_model(backend)
        bucket = 0
        if hasattr(model, "max_neighbors_for"):
            bucket = int(model.max_neighbors_for(pos, cell)) + 8
        return float(backend(pos, types, cell, bucket).energy)

    tol = 1e-5 * max(1.0, abs(surface.e_ref))
    checks = [
        ("ghost on a slab atom", [near_slab], [g], [], []),
        ("two overlapping ghosts", [mid, mid + 0.1 * n], [g, g], [], []),
    ]
    if real:
        checks.append(
            (
                "ghost next to a real atom",
                [mid, mid + 0.4 * n],
                [real[0], g],
                [mid],
                [real[0]],
            )
        )
    for label, pos, types, ref_pos, ref_types in checks:
        e = energy(pos, types)
        e_ref = energy(ref_pos, ref_types) if ref_pos else 0.0
        if not abs(e - e_ref) <= tol:
            raise ValueError(
                f"surface.ghost_species={symbol_map[g]!r} interacts with the "
                f"backend ({label}: energy {e:.6g} instead of {e_ref:.6g}).  "
                "Ghosts must interact with nothing; for lj give the ghost "
                "species epsilon 0 in a per-species epsilon list."
            )


def _resolve_surface(
    root: RootSpec,
    base_backend: EnergyBackend,
    *,
    symbol_map: dict[int, str],
    ladder: tuple[int, ...],
    offset: int,
) -> tuple[SurfaceGeometry, FrozenEnvironment]:
    """Load the slab and wrap ``base_backend`` around it.

    Returns ``(surface, backend)``.  ``backend`` evaluates the mobile atoms
    in the presence of the slab, relative to the bare-slab energy.
    ``symbol_map`` is the run's species map: from ``init.start_species``
    plus the slab (:func:`_surface_species_map`), or from the checkpoint on
    a restart.
    """
    spec = root.surface
    assert spec is not None
    slab_pos, slab_symbols, slab_cell = _slab_structure(root)

    code_of = {sym: code for code, sym in symbol_map.items()}
    missing = sorted(set(slab_symbols) - set(code_of))
    if missing:
        raise ValueError(
            f"surface.slab_file contains element(s) {missing} that the "
            f"run's species map {symbol_map} does not know."
        )
    fixed_types = np.asarray([code_of[s] for s in slab_symbols], np.int32)

    ghost_type = None
    if spec.ghost_species is not None:
        if spec.ghost_species not in code_of:
            raise ValueError(
                f"surface.ghost_species={spec.ghost_species!r} is not one of "
                f"the run's species {sorted(code_of)}.  Add it to "
                "init.start_species (atomic number 0 for 'X')."
            )
        if spec.ghost_species in slab_symbols:
            raise ValueError(
                f"surface.ghost_species={spec.ghost_species!r} also occurs "
                "in the slab; ghosts must be a species of their own."
            )
        ghost_type = code_of[spec.ghost_species]

    surface = build_surface_geometry(
        slab_pos,
        fixed_types,
        slab_symbols,
        slab_cell,
        region_height=spec.region_height,
        region_offset=spec.region_offset,
        lattice=spec.lattice.to_lattice() if spec.lattice else None,
        ghost_type=ghost_type,
    )
    e_ref = _slab_reference_energy(base_backend, surface, ladder, offset)
    surface = surface.with_e_ref(e_ref)
    backend = FrozenEnvironment(
        base_backend, surface.fixed_positions, surface.fixed_types, e_ref
    )
    if ghost_type is not None:
        _check_ghosts_do_not_interact(backend, surface, symbol_map)

    cutoff = getattr(base_backend, "r_cutoff", None)
    if cutoff is not None and surface.vacuum_gap < float(cutoff):
        logger.warning(
            "surface: the vacuum gap between the wall (z=%.3f A) and the "
            "periodic image of the slab bottom is %.3f A, below the backend "
            "cutoff %.3f A.  Mobile atoms near the wall interact with the "
            "bottom of the slab.  Enlarge the cell along c or lower "
            "surface.region_height.",
            surface.z_hi,
            surface.vacuum_gap,
            float(cutoff),
        )
    logger.info(
        "[resolve] slab run: %d fixed atoms, region %.3f..%.3f A "
        "(area %.3f A^2), e_ref=%.6f%s",
        surface.n_fixed,
        surface.z_lo,
        surface.z_hi,
        surface.area,
        e_ref,
        "" if ghost_type is None else f", ghosts={spec.ghost_species}",
    )
    return surface, backend


def _setup_surface(
    root: RootSpec,
    base_backend: EnergyBackend,
    backend_cfg: BackendConfig,
    symbol_map: dict[int, str],
) -> tuple[SurfaceGeometry, FrozenEnvironment, Any]:
    """Everything a slab run needs before its walkers are drawn.

    Returns ``(surface, backend, init_valid_fn)``: the geometry, the backend
    with the slab folded in, and the predicate the initial walkers are drawn
    under (all configured constraints, seeing the slab).  Shared by the
    single- and multi-replica resolvers.
    """
    _check_species_columns(root, symbol_map)
    surface, backend = _resolve_surface(
        root,
        base_backend,
        symbol_map=symbol_map,
        ladder=tuple(backend_cfg.max_neighbors_list),
        offset=int(backend_cfg.max_neighbors_offset),
    )
    # Initial walkers must already satisfy the constraints (the MWG gate
    # assumes it), so draw them under the constraints rather than failing
    # the check afterwards.
    preds = [
        d.build(**d.build_kwargs)
        for d in _build_constraint_descriptors(root, symbol_map, surface)
    ]

    def init_valid_fn(positions, types, cell):
        ok = jnp.asarray(True)
        for pred in preds:
            ok = ok & jnp.asarray(pred(positions, types, cell), bool)
        return ok

    return surface, backend, init_valid_fn


def _null_energy_fn(
    positions: jnp.ndarray,
    types: jnp.ndarray,
    cell: jnp.ndarray,
    max_neighbors: int,
) -> BackendResult:
    """Placeholder energy function returning zero, for grid-mode without a backend."""
    return BackendResult(energy=jnp.float32(0.0))


# ---------------------------------------------------------------------------
# ResolvedConfig (unified single-/multi-replica)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedConfig:
    """All library dataclasses produced by :func:`resolve`.

    Single-/multi-replica unified type.  Shape conventions:

    * ``batcher == SingleRun()``: arrays in ``init`` carry shape ``(K, ...)``.
      ``ensemble_params_per_run`` is a length-1 tuple.
    * ``batcher == PmapVmapRuns(G, P)``: arrays in ``init`` carry shape
      ``(n_total, K, ...)`` with ``n_total == G * P``.
      ``ensemble_params_per_run`` is a length-``n_total`` tuple in
      ``flat_idx = g * P + p`` order (matches ``init_ns_multi_gpu``).

    ``base_backend`` is the :class:`Hamiltonian` built from
    ``BackendSpec.build_backend()`` (the raw MACE / NeuralIL / LJ model) plus
    the soft-core term when configured — no ensemble correction.  The
    runtime adds an ``EnsembleTerm`` if needed; the resolver does the same
    locally just to compute initial energies on the right scale, then
    discards that Hamiltonian.
    """

    ns: NSConfig
    moves: tuple[MoveConfig, ...]
    move_descriptors: tuple[MoveKernel, ...]
    backend: BackendConfig
    base_backend: EnergyBackend
    output: OutputConfig
    termination: tuple[TerminationCriterion, ...]
    adaptation_policies: tuple[ResolvedAdaptationPolicy, ...]
    init: ResolvedInit
    cell: CellSpec
    # Per-replica ensemble params.  Length 1 for SingleRun; length n_total
    # for PmapVmapRuns.  Ordering is flat_idx = g * n_per_gpu + p.
    ensemble_params_per_run: tuple[dict, ...] = ()
    initial_walk_config: Any = None
    adaptation_cfg: Any = None
    inter_re_config: Any = None  # InterREConfig | None
    # Configuration constraints to enforce via the MWG gate. Empty when none
    # are configured (the common case). See jaxrens.constraints.
    constraint_descriptors: tuple[ConstraintDescriptor, ...] = ()
    # Batcher describing the (G, P) topology.  ``SingleRun`` when
    # n_total == 1, ``PmapVmapRuns(n_gpu, n_per_gpu)`` otherwise.
    # Consumed uniformly by ``_run_loop``, ``build_adapt_step``,
    # ``InterREManager`` and the dispatcher in ``cli/run.py``.
    batcher: BatchDescriptor | None = None
    # Slab geometry of a ``surface:`` run; ``None`` otherwise.  The walkers
    # hold only the mobile atoms; ``base_backend`` already includes the slab.
    surface: SurfaceGeometry | None = None


def _resolve_single_replica(
    root: RootSpec,
    *,
    ensemble_params: dict,
    shard_n_gpu: int = 1,
) -> ResolvedConfig:
    """Resolve ``root`` into a single-replica ``ResolvedConfig`` (n_total = 1).

    ``shard_n_gpu`` (default 1) selects the batcher:

    * ``1`` → :class:`SingleRun` (the historical behaviour).
    * ``> 1`` → :class:`ShardedSingleRun(n_gpu=shard_n_gpu)`.  The
      walker population is split across ``shard_n_gpu`` devices at
      ``init_ns_sharded`` time; ``run_sharded_from_config`` is the
      runtime dispatcher.

    The structural init layout is identical between the two — initial
    positions / energies / counts come out of the resolver as flat
    ``(K, ...)`` arrays.  The reshape to ``(G, K // G, ...)`` happens
    later in ``init_ns_sharded`` so this resolver doesn't need to know
    about the physical sharding layout.

    Validates ``n_live % shard_n_gpu == 0`` and rejects the
    ``inter_re ∧ shard_n_gpu > 1`` combination (sharded single run is
    one population — there's nothing to swap with).
    """
    if shard_n_gpu > 1:
        if root.run.n_live % shard_n_gpu != 0:
            raise ValueError(
                f"run.n_live ({root.run.n_live}) is not divisible by "
                f"run.shard_n_gpu ({shard_n_gpu}).  Adjust n_live or "
                f"shard_n_gpu so that n_live % shard_n_gpu == 0."
            )
        if root.inter_re is not None:
            raise ValueError(
                "run.shard_n_gpu > 1 is incompatible with inter_re.  "
                "Sharded single run holds one population spread across "
                "GPUs — there's no second replica to swap with.  "
                "Either remove inter_re or set shard_n_gpu = 1 (and "
                "supply a multi-replica axis like ensemble.pressure: "
                "[...] for inter-RE)."
            )
    # Scale iteration-counted fields once at the top so every downstream read
    # of root.{output,run,adaptation,inter_re,termination} sees absolute-iter
    # values (see ``_apply_interval_units`` for the field list).
    #
    # ``ensemble_params`` is passed in by ``resolve`` (the caller already
    # built it via ``root.ensemble.to_ensemble_params(cohort_index=0)``).
    pressure = ensemble_params.get("pressure", None)
    chemical_potentials = ensemble_params.get("chemical_potentials", None)

    seed = root.run.seed

    ns = NSConfig(
        n_live=root.run.n_live,
        max_iterations=root.run.max_iterations,
        convergence_threshold=root.run.convergence_threshold,
        n_mcmc_steps=root.run.n_mcmc_steps,
        n_extra=root.run.n_extra,
        n_cull=root.run.n_cull,
        seed=seed,
    )

    backend = root.backend.to_backend_config()
    base_backend = root.backend.build_backend()

    # Soft-core repulsion term.  Rebinds ``base_backend`` so both
    # single-replica and downstream multi-replica / rejection-mode init
    # paths inherit it automatically.
    base_backend = Hamiltonian(base_backend)
    if backend.softcore_repulsion is not None:
        from jaxrens.backends.softcore import SoftCoreTerm

        base_backend = base_backend.with_terms(
            SoftCoreTerm(**backend.softcore_repulsion)
        )

    # Slab run: fold the fixed slab into the backend.  From here on every
    # consumer (init, finalize, moves, runtime) sees only the mobile atoms.
    surface: SurfaceGeometry | None = None
    surface_symbol_map: dict[int, str] | None = None
    surface_restart_init: ResolvedInit | None = None
    init_valid_fn = None
    if root.surface is not None:
        if root.init.restart_file is not None:
            # Type codes come from the checkpoint.  The bulk cell checks do
            # not apply; the cells are compared with the slab's below.
            surface_restart_init = _resolve_init_restart(
                root.init, root.cell, ns.n_live, validate_cells=False
            )
            surface_symbol_map = dict(surface_restart_init.symbol_map)
        else:
            surface_symbol_map = _surface_species_map(root, base_backend)
        surface, base_backend, init_valid_fn = _setup_surface(
            root, base_backend, backend, surface_symbol_map
        )
        if surface_restart_init is not None:
            _check_surface_cells(
                surface_restart_init.initial_cells,
                surface,
                root.init.restart_file,
            )

    # For initial-energy evaluation, locally add an EnsembleTerm so the
    # resolver's energies match the NS-loop scale (U + P*V - μ·N) — without
    # this, walkers are initialized with bare LJ energies while the MWG
    # step_fn returns ensemble-corrected energies, causing systematic
    # emax < new_energy for all cell moves and 100% rejection from the first
    # adapt call.  Discarded after _resolve_init returns; only ``base_backend``
    # crosses the resolver boundary, leaving wrapping to the runtime.
    if pressure is not None or chemical_potentials is not None:
        import jax.numpy as jnp

        init_energy_backend = base_backend.with_terms(
            EnsembleTerm(
                pressure=float(pressure) if pressure is not None else 0.0,
                chemical_potentials=(
                    jnp.asarray(chemical_potentials, dtype=jnp.float32)
                    if chemical_potentials is not None
                    else None
                ),
            )
        )
    else:
        init_energy_backend = base_backend

    output = OutputConfig(
        format=root.output.format,
        traj_interval=root.output.traj_interval,
        snapshot_interval=root.output.snapshot_interval,
        checkpoint_interval=root.output.checkpoint_interval,
        info_interval=root.output.info_interval,
        out_file_prefix=root.output.out_file_prefix,
        working_dir=Path(root.output.working_dir),
        log_level=root.output.log_level,
        flush_interval=int(root.output.flush_interval),
        save_acc_rates=root.output.save_acc_rates,
        acc_rates_interval=int(root.output.acc_rates_interval),
        save_max_neighbors=root.output.save_max_neighbors,
        max_neighbors_interval=int(root.output.max_neighbors_interval),
        save_re_stats=root.output.save_re_stats,
        temperature_lag_interval=root.output.temperature_lag_interval,
        temperature_interval=int(root.output.temperature_interval),
        temperature_kB=float(root.output.temperature_kB),
        collision_check_threshold=root.output.collision_check_threshold,
        collision_check_interval=int(root.output.collision_check_interval),
        wrap_atoms=bool(root.output.wrap_atoms),
        snapshot_clean=bool(root.output.snapshot_clean),
    )

    # Build termination criteria.  ``IterationTermination`` is only added
    # when the user explicitly set ``run.max_iterations`` — when ``None``
    # the loop is bounded only by the user's other criteria (e.g.
    # prior_mass).  Dead-point history is host-side and unbounded by JAX
    # static-shape constraints, so there is no separate storage cap.
    if root.termination is not None:
        termination = tuple(
            spec.to_criterion(n_live=ns.n_live, n_cull=ns.n_cull)
            for spec in root.termination
        )
    else:
        termination = (
            PriorMassTermination(
                ns.n_live, ns.convergence_threshold, n_cull=ns.n_cull
            ),
        )
    if ns.max_iterations is not None:
        termination = termination + (IterationTermination(ns.max_iterations),)

    adaptation_policies = tuple(
        root.adaptation.resolve_for(m._effective_name()) for m in root.moves
    )

    if surface_restart_init is not None:
        resolved_init = surface_restart_init
    else:
        resolved_init = _resolve_init(
            root.init,
            n_live=ns.n_live,
            seed=seed,
            energy_backend=init_energy_backend,
            cell_cfg=root.cell,
            surface=surface,
            init_valid_fn=init_valid_fn,
        )
        if (
            surface is not None
            and resolved_init.symbol_map != surface_symbol_map
        ):
            raise AssertionError(
                "slab run: species map of the initial walkers "
                f"{resolved_init.symbol_map} differs from the one the slab "
                f"was typed with {surface_symbol_map}; this is a jaxrens bug."
            )

    # Single consolidated finalize for the single-run path.  Multi-run has
    # its own equivalent seam in ``_resolve_multi_replica`` after stacking.
    # Passes ``ladder``/``offset`` from the backend config so the chosen
    # initial bucket matches ``cli/run.py``'s starting-bucket pick
    # (previously this path used the legacy ``int(max(counts))`` fallback).
    initial_energies, initial_counts = _finalise_initial_energies_and_counts(
        init_energy_backend,
        resolved_init.initial_positions,
        resolved_init.initial_types,
        resolved_init.initial_cells,
        batcher=SingleRun(),
        ladder=tuple(backend.max_neighbors_list),
        offset=int(backend.max_neighbors_offset),
    )
    resolved_init = replace(
        resolved_init,
        initial_energies=initial_energies,
        initial_max_neighbor_counts=initial_counts,
    )

    # Derive n_atoms from the resolved initial positions rather than from a
    # config field — this is the single canonical source of truth.
    n_atoms = int(resolved_init.initial_positions.shape[-2])

    if surface is None:
        _warn_if_lj_cutoff_unsafe(root.backend, root.cell, n_atoms)

    import dataclasses as _dc

    sheets = _resolve_sheets(root, resolved_init)

    moves = tuple(m.to_move_config() for m in root.moves)
    move_descriptors = tuple(
        _dc.replace(
            _move_descriptor(
                m,
                n_atoms=n_atoms,
                cell_cfg=root.cell,
                symbol_map=resolved_init.symbol_map,
                sheets=sheets,
                surface=surface,
            ),
            min_rate=policy.min_rate,
            max_rate=policy.max_rate,
            adjust_factor=policy.adjust_factor,
            step_size_max=policy.step_size_max,
        )
        for m, policy in zip(root.moves, adaptation_policies)
    )
    _check_per_move(root, move_descriptors)

    constraint_descriptors = _resolve_constraints(root, resolved_init, surface)

    if shard_n_gpu > 1:
        from jaxrens.sampling.batch_descriptor import ShardedSingleRun

        chosen_batcher: BatchDescriptor = ShardedSingleRun(n_gpu=shard_n_gpu)
    else:
        chosen_batcher = SingleRun()

    return ResolvedConfig(
        ns=ns,
        moves=moves,
        move_descriptors=move_descriptors,
        constraint_descriptors=constraint_descriptors,
        backend=backend,
        base_backend=base_backend,
        output=output,
        termination=termination,
        adaptation_policies=adaptation_policies,
        init=resolved_init,
        cell=root.cell,
        ensemble_params_per_run=(ensemble_params,),
        initial_walk_config=root.init.initial_walk,
        adaptation_cfg=root.adaptation,
        inter_re_config=(
            root.inter_re.to_inter_re_config()
            if root.inter_re is not None
            else None
        ),
        batcher=chosen_batcher,
        surface=surface,
    )


# ---------------------------------------------------------------------------
# Multi-replica resolution helpers (PmapVmapRuns(G, P))
# ---------------------------------------------------------------------------


def _local_device_count() -> int:
    """Read jax.local_devices() at resolve time (lazy: module-level jax import)."""
    return len(jax.local_devices())


def _derive_replica_axes(
    root: RootSpec,
) -> tuple[int, int, int, list[dict]]:
    """Compute (n_total, n_gpu, n_per_gpu, ensemble_params_per_run).

    Rules:
        * Single replica-axis list drives n_total: pressure list, composition
          targets, or chemical potentials.
        * If more than one list is present, lengths must agree.
        * ``n_gpu = len(jax.local_devices())``, clamped to ``n_total`` with a
          warning when the device count exceeds replica count.
        * ``n_total % n_gpu == 0`` must hold → ``n_per_gpu = n_total // n_gpu``.
        * Returns an empty list of per-run params if n_total == 1 (caller uses
          single-run path).

    Raises:
        ValueError: On any inconsistency described above.
    """
    # ---- Gather per-replica axis lengths ------------------------------------
    # The ensemble spec owns its own replica axis (NPT pressure list, semi_grand
    # μ / pressure list); ask it generically rather than special-casing keys.
    ensemble_cohort = root.ensemble.cohort_size()

    comp_targets: list[list[int]] | None = None
    chem_pots: list[list[float]] | None = None
    if root.inter_re is not None:
        if root.inter_re.flavor == "xrens":
            comp_targets = list(root.inter_re.composition_targets or [])
        elif root.inter_re.flavor == "semi_grand":
            # μ may come from the ensemble spec OR inter_re, never both.
            if isinstance(root.ensemble, SemiGrandEnsembleSpec):
                raise ValueError(
                    "Conflicting chemical potentials: both ensemble "
                    "(type=semi_grand) and inter_re (flavor=semi_grand) specify "
                    "chemical_potentials. Set them in exactly one place."
                )
            chem_pots = list(root.inter_re.chemical_potentials or [])
        elif root.inter_re.flavor == "pressure" and ensemble_cohort <= 1:
            raise ValueError(
                "inter_re.flavor='pressure' requires a list-valued "
                "ensemble.pressure with at least 2 entries (one per replica)."
            )

    lengths: list[tuple[str, int]] = []
    if ensemble_cohort > 1:
        lengths.append(("ensemble", ensemble_cohort))
    if comp_targets:
        lengths.append(("inter_re.composition_targets", len(comp_targets)))
    if chem_pots:
        lengths.append(("inter_re.chemical_potentials", len(chem_pots)))

    if not lengths:
        # Single replica.  No per-run params.
        return 1, 1, 1, []

    # All replica-axis lists must have the same length.
    n_total = lengths[0][1]
    for name, n in lengths[1:]:
        if n != n_total:
            raise ValueError(
                f"Multi-run axis length mismatch: {lengths[0][0]}={n_total} "
                f"vs {name}={n}."
            )

    # ---- Device topology ----------------------------------------------------
    n_detected = _local_device_count()
    if n_detected > n_total:
        logger.warning(
            "jax.local_devices() reports %d device(s) but only %d replicas "
            "requested; clamping n_gpu=%d (extra devices sit idle).",
            n_detected,
            n_total,
            n_total,
        )
        n_gpu = n_total
    else:
        n_gpu = max(1, n_detected)
    if n_total % n_gpu != 0:
        raise ValueError(
            f"Multi-run replica count ({n_total}) is not divisible by the "
            f"detected device count ({n_gpu}). Either adjust the replica "
            f"list length or the SLURM --gres=gpu:N allocation so that "
            f"n_total % n_gpu == 0."
        )
    n_per_gpu = n_total // n_gpu

    # ---- Build per-replica ensemble_params dicts ----------------------------
    # Start from the ensemble spec's own params (handles pressure-unit
    # conversion, μ vectors, and scalar→broadcast), then layer on the
    # inter_re-specific axes.  ``cohort_index`` broadcasts when the ensemble is
    # scalar (cohort 1) and indexes per-replica when it's a list.
    params_per_run: list[dict] = []
    for r in range(n_total):
        cohort_index = r if ensemble_cohort > 1 else 0
        params: dict = dict(
            root.ensemble.to_ensemble_params(cohort_index=cohort_index)
        )
        # Normalise vector leaves (e.g. chemical_potentials) to device arrays.
        if "chemical_potentials" in params:
            params["chemical_potentials"] = jnp.asarray(
                params["chemical_potentials"], dtype=jnp.float32
            )
        if comp_targets:
            params["target_composition"] = jnp.asarray(
                comp_targets[r], dtype=jnp.int32
            )
        if chem_pots:
            params["chemical_potentials"] = jnp.asarray(
                chem_pots[r], dtype=jnp.float32
            )
        params_per_run.append(params)

    return n_total, n_gpu, n_per_gpu, params_per_run


def _resolve_multi_replica(
    root: RootSpec,
    *,
    n_total: int,
    n_gpu: int,
    n_per_gpu: int,
    params_per_run: list[dict],
) -> ResolvedConfig:
    """Resolve ``root`` into a multi-replica (PmapVmapRuns) ``ResolvedConfig``.

    Builds per-replica initial positions / cells / energies by calling
    ``_resolve_init`` once per replica with its own seed and EnsembleTerm
    (so initial energies already include the replica's P·V term).  Stacks the
    per-replica arrays along axis 0 to produce ``(n_total, K, ...)`` pytrees,
    then runs a single consolidated PmapVmapRuns finalize so that resolver,
    burn-in, and NS step all dispatch through the same ``PmapVmapRuns(G, P)``
    batcher.

    Topology (``n_total``, ``n_gpu``, ``n_per_gpu``, ``params_per_run``) is
    pre-computed by :func:`resolve` via :func:`_derive_replica_axes` and
    passed through, so this helper does not re-derive it.
    """
    logger.info(
        "[resolve] multi-run topology: n_total=%d replicas across n_gpu=%d "
        "device(s), n_per_gpu=%d",
        n_total,
        n_gpu,
        n_per_gpu,
    )

    # Single batcher instance shared by the consolidated initial-energy
    # finalize below and the ResolvedConfig dataclass we construct at the
    # end of this function — so resolver, burn-in, and NS step all
    # dispatch through the *same* PmapVmapRuns(G, P) instance.  Burn-in
    # and NS step pick it up from ``ResolvedConfig.batcher`` (see
    # ``run_multi_gpu_from_config``).
    batcher = PmapVmapRuns(n_gpu=n_gpu, n_per_gpu=n_per_gpu)

    # Base (unwrapped) backend — the multi-GPU dispatch wraps it once.
    logger.info(
        "[resolve] building base backend (%s)", root.backend.__class__.__name__
    )
    base_backend = root.backend.build_backend()
    backend_cfg = root.backend.to_backend_config()

    # Soft-core repulsion term.  Rebinds ``base_backend`` so the
    # per-replica EnsembleTerm below and the runtime in
    # ``run_multi_gpu_from_config`` both inherit it.
    base_backend = Hamiltonian(base_backend)
    if backend_cfg.softcore_repulsion is not None:
        from jaxrens.backends.softcore import SoftCoreTerm

        base_backend = base_backend.with_terms(
            SoftCoreTerm(**backend_cfg.softcore_repulsion)
        )

    # A per-replica EnsembleTerm is added below for the *rejection-mode*
    # ceiling check inside ``_sample_per_walker_positions`` (grid mode
    # doesn't use it).  The actual initial-energy compute is deferred
    # to a single consolidated call below — per-replica pressure flows
    # through ``ensemble_params`` rather than separate backend objects.

    # --- Multi-replica restart: load once, slice per replica --------------
    # When ``init.restart_file`` is set, every replica's positions / cells /
    # types come from the checkpoint instead of from the fresh species path.
    # We load the checkpoint exactly once and verify its shape matches the
    # YAML's (n_gpu, n_per_gpu) topology before slicing into per-replica
    # ResolvedInits.  This bypasses ``_resolve_init`` entirely on the restart
    # branch — that helper only knows the scalar single-run case.
    batched_restart: BatchedRestart | None = None
    if root.init.restart_file is not None:
        try:
            batched_restart = load_restart_batched(
                Path(root.init.restart_file)
            )
        except ValueError as exc:
            # ``load_restart_batched`` raises when the checkpoint is a scalar
            # single-run snapshot.  Re-raise with a multi-replica-specific
            # message that names both ``restart_file`` and the expected
            # ``n_total`` so the user can see which side of the mismatch to
            # fix without parsing the lower-level loader's diagnostics.
            if "single-run checkpoint" in str(exc):
                raise ValueError(
                    f"restart_file at {root.init.restart_file!r} is a scalar "
                    f"single-run checkpoint, but the current YAML implies "
                    f"n_total={n_total} replicas (n_gpu={n_gpu}, "
                    f"n_per_gpu={n_per_gpu}). Multi-replica resume requires a "
                    f"batched checkpoint with matching n_total."
                ) from exc
            raise
        if batched_restart.n_total != n_total:
            raise ValueError(
                f"restart_file checkpoint has n_total={batched_restart.n_total} "
                f"replicas (n_gpu={batched_restart.n_gpu}, "
                f"n_per_gpu={batched_restart.n_per_gpu}) but the current "
                f"YAML implies n_total={n_total} "
                f"(n_gpu={n_gpu}, n_per_gpu={n_per_gpu}). "
                f"Match the replica-list length (ensemble.pressure / "
                f"inter_re.*) to the checkpoint, or restart into a different "
                f"output dir."
            )
        # Cross-topology check (G mismatch) when both sides have >1 GPU is
        # raised inside ``load_restart_batched`` already.  The other case —
        # saved n_gpu=1 (VmapRuns) but current n_gpu>1 — we accept: the data
        # is the same n_total replicas, just re-tiled across devices.
        if batched_restart.n_gpu != n_gpu and batched_restart.n_gpu != 1:
            raise ValueError(
                f"restart_file checkpoint topology (n_gpu="
                f"{batched_restart.n_gpu}) does not match the current host "
                f"(n_gpu={n_gpu}). Cross-topology restart is only supported "
                f"when the saved checkpoint has n_gpu=1."
            )

    # Slab run: one slab, one geometry and one wrapped backend for every
    # replica; only the walkers (and, for XRENS, their compositions) differ.
    surface: SurfaceGeometry | None = None
    surface_init_valid_fn = None
    if root.surface is not None:
        surface_symbol_map = (
            dict(batched_restart.symbol_map)
            if batched_restart is not None
            else _surface_species_map(root, base_backend)
        )
        surface, base_backend, surface_init_valid_fn = _setup_surface(
            root, base_backend, backend_cfg, surface_symbol_map
        )
        if batched_restart is not None:
            _check_surface_cells(
                batched_restart.cells, surface, root.init.restart_file
            )

    per_run_init: list[ResolvedInit] = []
    for r in range(n_total):
        p = params_per_run[r].get("pressure", None)
        # Seed policy: distinct per-replica seed = root.run.seed + r.
        seed_r = root.run.seed + r
        logger.info(
            "[resolve] replica %d/%d: seed=%d%s",
            r + 1,
            n_total,
            seed_r,
            f", pressure={p:.4g}" if p is not None else "",
        )
        if batched_restart is not None:
            # Mode D (multi-replica): slice the pre-loaded checkpoint.
            # Energies / neighbor counts left as None — the consolidated
            # finalize below recomputes them from the loaded positions.
            init_r = ResolvedInit(
                initial_positions=batched_restart.positions[r],
                initial_types=batched_restart.types[r],
                initial_cells=batched_restart.cells[r],
                initial_energies=None,
                initial_max_neighbor_counts=None,
                symbol_map=batched_restart.symbol_map,
                restart_state=None,  # 2-D list attached at the stacked level
            )
        else:
            per_run_backend = (
                base_backend.with_terms(EnsembleTerm(pressure=float(p)))
                if p is not None
                else base_backend
            )
            init_r = _resolve_init(
                root.init,
                n_live=root.run.n_live,
                seed=seed_r,
                energy_backend=per_run_backend,
                cell_cfg=root.cell,
                surface=surface,
                init_valid_fn=surface_init_valid_fn,
                composition=(
                    params_per_run[r].get("target_composition")
                    if surface is not None
                    else None
                ),
            )
        per_run_init.append(init_r)

    # Validate structural shapes (energies/counts are None at this
    # point — the consolidated finalize fills them in below).
    ref = per_run_init[0]
    for r, init_r in enumerate(per_run_init):
        for field_name in (
            "initial_positions",
            "initial_types",
            "initial_cells",
        ):
            a = getattr(ref, field_name)
            b = getattr(init_r, field_name)
            if a is None or b is None:
                if (a is None) != (b is None):
                    raise RuntimeError(
                        f"Per-replica init disagreement at r={r}, field {field_name}: "
                        f"one is None, the other isn't."
                    )
            elif a.shape != b.shape:
                raise RuntimeError(
                    f"Per-replica init shape mismatch at r={r}, field "
                    f"{field_name}: ref={a.shape} vs r={b.shape}."
                )

    initial_positions = jnp.stack(
        [x.initial_positions for x in per_run_init], axis=0
    )
    initial_cells = (
        jnp.stack([x.initial_cells for x in per_run_init], axis=0)
        if per_run_init[0].initial_cells is not None
        else None
    )
    # This allows for varying types across replicas.
    initial_types = jnp.stack([x.initial_types for x in per_run_init], axis=0)

    # --- Consolidated finalize on stacked (G, P, K, ...) arrays -----------
    # Reshape (n_total, K, ...) → (G, P, K, ...) and run a single
    # PmapVmapRuns finalize.  This parallel-compiles the energy
    # function across G GPUs at the same shape burn-in / NS step use,
    # so all three stages share one JIT cache slot.
    K_axis = initial_positions.shape[1]
    n_atoms = initial_positions.shape[2]
    reshaped_positions = initial_positions.reshape(
        n_gpu, n_per_gpu, K_axis, n_atoms, 3
    )
    reshaped_cells = (
        initial_cells.reshape(n_gpu, n_per_gpu, K_axis, 3, 3)
        if initial_cells is not None
        else None
    )

    reshaped_types = (
        initial_types.reshape(n_gpu, n_per_gpu, K_axis, n_atoms)
        if initial_types is not None
        else None
    )

    # Thread the per-replica ensemble params the runtime NS loop uses
    # (``ensemble_params_per_run``) into the consolidated initial-energy
    # compute, so resolved initial energies include the same P·V and −μ·N
    # terms the EnsembleTerm applies at runtime — matching by construction.
    # ``EnsembleTerm`` reads exactly these keys; others (e.g.
    # ``target_composition``) are not energy terms and are not threaded.
    _ENERGY_KEYS = ("pressure", "chemical_potentials")
    ensemble_params_batched = _stack_ensemble_params(
        params_per_run, _ENERGY_KEYS, (n_gpu, n_per_gpu)
    )

    # If any replica carries an energy-relevant ensemble param, all replicas
    # share one EnsembleTerm and their per-replica params flow through
    # ``ensemble_params``; otherwise use the base Hamiltonian as is.
    if ensemble_params_batched is not None:
        finalize_backend = base_backend.with_terms(EnsembleTerm(pressure=0.0))
    else:
        finalize_backend = base_backend

    initial_energies, initial_counts = _finalise_initial_energies_and_counts(
        finalize_backend,
        reshaped_positions,
        reshaped_types,
        reshaped_cells,
        batcher=batcher,
        ladder=tuple(backend_cfg.max_neighbors_list),
        offset=int(backend_cfg.max_neighbors_offset),
        ensemble_params_batched=ensemble_params_batched,
    )

    # Collapse the (G, P, K, ...) shape back to (n_total, K, ...) so
    # downstream code (e.g. the dispatcher) sees the layout it
    # already handles.  ``init_ns_multi_gpu`` accepts both shapes.
    initial_positions = reshaped_positions.reshape(n_total, K_axis, n_atoms, 3)
    initial_cells = (
        reshaped_cells.reshape(n_total, K_axis, 3, 3)
        if reshaped_cells is not None
        else None
    )
    initial_types = (
        reshaped_types.reshape(n_total, K_axis, n_atoms)
        if reshaped_types is not None
        else None
    )

    if initial_energies is not None:
        initial_energies = initial_energies.reshape(n_total, K_axis)
    if initial_counts is not None:
        initial_max_neighbor_counts = initial_counts.reshape(n_total, K_axis)
    else:
        initial_max_neighbor_counts = None

    # symbol_map, restart_state from ref (must be identical across replicas).
    symbol_map = per_run_init[0].symbol_map
    # For the multi-replica restart branch, the 2-D bundle list was loaded
    # once at the top of this function; attach it here so the dispatcher in
    # ``run_multi_gpu_from_config`` can forward it as ``restart_states=`` to
    # ``run_ns_multi_gpu``.  Reshape from saved n_gpu=1 to (n_gpu_current,
    # n_per_gpu_current) when the host re-tiles the replicas across more
    # devices than the checkpoint was saved on (saved n_gpu=1 → current n_gpu>1).
    restart_state_2d: list[list[RestartBundle]] | None = None
    if batched_restart is not None:
        if batched_restart.n_gpu == n_gpu:
            restart_state_2d = batched_restart.bundles_2d
        else:
            # saved n_gpu=1 retile case: flatten then re-nest as (n_gpu, n_per_gpu).
            flat = batched_restart.bundles_flat
            restart_state_2d = [
                flat[g * n_per_gpu : (g + 1) * n_per_gpu] for g in range(n_gpu)
            ]
    stacked_init = ResolvedInit(
        initial_positions=initial_positions,
        initial_types=initial_types,
        initial_cells=initial_cells,
        initial_energies=initial_energies,
        initial_max_neighbor_counts=initial_max_neighbor_counts,
        symbol_map=symbol_map,
        restart_state=restart_state_2d,
    )

    # ns_config with derived topology fields.
    ns = NSConfig(
        n_live=root.run.n_live,
        max_iterations=root.run.max_iterations,
        convergence_threshold=root.run.convergence_threshold,
        n_mcmc_steps=root.run.n_mcmc_steps,
        n_extra=root.run.n_extra,
        n_cull=root.run.n_cull,
        seed=root.run.seed,
        inter_re=(
            root.inter_re.to_inter_re_config()
            if root.inter_re is not None
            else None
        ),
        n_gpu=n_gpu,
        n_per_gpu=n_per_gpu,
    )

    output = OutputConfig(
        format=root.output.format,
        traj_interval=root.output.traj_interval,
        snapshot_interval=root.output.snapshot_interval,
        checkpoint_interval=root.output.checkpoint_interval,
        info_interval=root.output.info_interval,
        out_file_prefix=root.output.out_file_prefix,
        working_dir=Path(root.output.working_dir),
        log_level=root.output.log_level,
        flush_interval=int(root.output.flush_interval),
        save_acc_rates=root.output.save_acc_rates,
        acc_rates_interval=int(root.output.acc_rates_interval),
        save_max_neighbors=root.output.save_max_neighbors,
        max_neighbors_interval=int(root.output.max_neighbors_interval),
        save_re_stats=root.output.save_re_stats,
        temperature_lag_interval=root.output.temperature_lag_interval,
        temperature_interval=int(root.output.temperature_interval),
        temperature_kB=float(root.output.temperature_kB),
        collision_check_threshold=root.output.collision_check_threshold,
        collision_check_interval=int(root.output.collision_check_interval),
        wrap_atoms=bool(root.output.wrap_atoms),
        snapshot_clean=bool(root.output.snapshot_clean),
    )

    # Same termination logic as the single-run path: default to PriorMass
    # only; append IterationTermination only when max_iterations is set.
    if root.termination is not None:
        termination = tuple(
            spec.to_criterion(n_live=ns.n_live, n_cull=ns.n_cull)
            for spec in root.termination
        )
    else:
        termination = (
            PriorMassTermination(
                ns.n_live, ns.convergence_threshold, n_cull=ns.n_cull
            ),
        )
    if ns.max_iterations is not None:
        termination = termination + (IterationTermination(ns.max_iterations),)

    adaptation_policies = tuple(
        root.adaptation.resolve_for(m._effective_name()) for m in root.moves
    )

    n_atoms = int(stacked_init.initial_positions.shape[-2])
    if surface is None:
        _warn_if_lj_cutoff_unsafe(root.backend, root.cell, n_atoms)

    import dataclasses as _dc

    sheets = _resolve_sheets(root, stacked_init)

    moves = tuple(m.to_move_config() for m in root.moves)
    move_descriptors = tuple(
        _dc.replace(
            _move_descriptor(
                m,
                n_atoms=n_atoms,
                cell_cfg=root.cell,
                symbol_map=stacked_init.symbol_map,
                sheets=sheets,
                surface=surface,
            ),
            min_rate=policy.min_rate,
            max_rate=policy.max_rate,
            adjust_factor=policy.adjust_factor,
            step_size_max=policy.step_size_max,
        )
        for m, policy in zip(root.moves, adaptation_policies)
    )
    _check_per_move(root, move_descriptors)

    constraint_descriptors = _resolve_constraints(root, stacked_init, surface)

    return ResolvedConfig(
        ns=ns,
        moves=moves,
        move_descriptors=move_descriptors,
        constraint_descriptors=constraint_descriptors,
        backend=backend_cfg,
        base_backend=base_backend,
        output=output,
        termination=termination,
        adaptation_policies=adaptation_policies,
        init=stacked_init,
        cell=root.cell,
        ensemble_params_per_run=tuple(params_per_run),
        initial_walk_config=root.init.initial_walk,
        adaptation_cfg=root.adaptation,
        inter_re_config=(
            root.inter_re.to_inter_re_config()
            if root.inter_re is not None
            else None
        ),
        batcher=batcher,
        surface=surface,
    )


# ---------------------------------------------------------------------------
# Plan phase — decisions the resolver can make without building or running
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedPlan:
    """What the resolver can decide without materialising anything.

    Splitting the resolver in two lets ``jaxrens validate`` answer the
    questions people actually ask of it — is the topology legal, do the
    referenced files exist, does the cell prior fit the cutoff — without
    loading an energy model, placing walkers, or compiling a kernel.  On the
    Lennard-Jones example that is ~0.4 s of work instead of ~15 s, and the
    gap is far wider for an MLIP backend.

    A plan is *not* enough to run: it deliberately holds no backend, no
    positions and no energies.  :func:`resolve` builds on top of it.

    Attributes:
        root: The config after interval-unit scaling — every iteration-counted
            field is in absolute iterations.
        n_total: Total replica count implied by the config.
        n_gpu: Devices the replicas are spread over.
        n_per_gpu: Replicas per device (``n_total // n_gpu``).
        ensemble_params_per_run: Per-replica ensemble params; empty when
            ``n_total == 1`` (see ``_derive_replica_axes``).
        n_atoms: Atom count when it is derivable from the config alone, else
            ``None`` — a walker-set or restart file carries it in the data,
            and reading that is materialisation.
        topology: Human-readable one-line description of the dispatch shape.
    """

    root: RootSpec
    n_total: int
    n_gpu: int
    n_per_gpu: int
    ensemble_params_per_run: list[dict]
    n_atoms: int | None
    topology: str


def _plan_n_atoms(root: RootSpec) -> int | None:
    """Atom count from the config alone, or ``None`` if it needs the data.

    ``start_species`` carries the counts outright; a structure file gives them
    up for a single cheap read.  A walker set or a restart bundle stores the
    count inside arrays whose loading is exactly the work the plan phase
    exists to avoid, so those report ``None``.
    """
    init = root.init
    if init.start_species is not None:
        return sum(init.parsed_species().values())
    if init.start_config_file is not None:
        try:
            from ase.io import read as ase_read

            return len(ase_read(str(init.start_config_file), index=0))
        except Exception:  # unreadable / bad format -> reported by _plan_paths
            return None
    return None


def _plan_paths(root: RootSpec) -> None:
    """Check that every path the config names exists and is readable.

    Cheap stand-in for the confidence the old full-resolve default gave: it
    catches the mistyped checkpoint or structure path — by far the most
    common way a config fails minutes into a job — without paying to load
    what is behind it.  It cannot tell you the file is *valid*; only
    ``resolve`` can.

    Raises:
        FileNotFoundError: If a referenced path does not exist.
        PermissionError: If it exists but cannot be read.
    """
    candidates: list[tuple[str, object]] = [
        ("init.start_config_file", root.init.start_config_file),
        ("init.start_walker_set", root.init.start_walker_set),
        ("init.restart_file", root.init.restart_file),
    ]
    checkpoint = getattr(root.backend, "checkpoint_path", None)
    # A Nequix ``checkpoint_path`` may name a bundled model rather than a
    # file on disk, so only check it when it looks like a path.
    if isinstance(checkpoint, str) and (
        os.sep in checkpoint or checkpoint.endswith((".pkl", ".model", ".nqx"))
    ):
        candidates.append(("backend.checkpoint_path", Path(checkpoint)))
    for key, value in candidates:
        if value is None:
            continue
        path = Path(str(value))
        if not path.exists():
            raise FileNotFoundError(f"{key}: {path} does not exist.")
        if not os.access(path, os.R_OK):
            raise PermissionError(f"{key}: {path} exists but is not readable.")


def _describe_topology(
    root: RootSpec, n_total: int, n_gpu: int, n_per_gpu: int
) -> str:
    """One-line description of the dispatch shape this config implies."""
    if n_total == 1:
        if root.run.shard_n_gpu > 1:
            return (
                f"ShardedSingleRun (1 replica, sharded across "
                f"{root.run.shard_n_gpu} GPUs)"
            )
        return "SingleRun (1 replica, 1 GPU)"
    return f"n_gpu={n_gpu} × n_per_gpu={n_per_gpu} = {n_total} replica(s)"


def resolve_plan(
    root: RootSpec, *, geometry_checks: bool = True
) -> ResolvedPlan:
    """Make every resolver decision that needs no backend and no walkers.

    Args:
        root: Fully validated pydantic config.
        geometry_checks: Run the cell-prior geometry warnings here.  Set
            ``False`` from :func:`resolve`, which runs them further down with
            an exact ``n_atoms`` and would otherwise emit each twice.

    Returns:
        The :class:`ResolvedPlan` for this config.

    Raises:
        ValueError: On an illegal topology, an incompatible ``shard_n_gpu``,
            or a referenced path that is missing or unreadable.
    """
    root = _apply_interval_units(root)
    n_total, n_gpu, n_per_gpu, params_per_run = _derive_replica_axes(root)

    if n_total > 1 and root.run.shard_n_gpu > 1:
        raise ValueError(
            f"run.shard_n_gpu ({root.run.shard_n_gpu}) is incompatible "
            f"with the multi-replica topology implied by this config "
            f"(n_total = {n_total} > 1).  Sharded single-run holds one "
            f"population spread across GPUs; multi-replica runs hold "
            f"n_total *independent* populations.  Pick one — remove the "
            f"replica-axis list (ensemble.pressure / inter_re.*) or set "
            f"shard_n_gpu = 1."
        )

    _plan_paths(root)
    n_atoms = _plan_n_atoms(root)
    if geometry_checks and n_atoms is not None:
        _warn_if_lj_cutoff_unsafe(root.backend, root.cell, n_atoms)

    return ResolvedPlan(
        root=root,
        n_total=n_total,
        n_gpu=n_gpu,
        n_per_gpu=n_per_gpu,
        ensemble_params_per_run=params_per_run,
        n_atoms=n_atoms,
        topology=_describe_topology(root, n_total, n_gpu, n_per_gpu),
    )


def resolve(root: RootSpec) -> ResolvedConfig:
    """Translate a validated ``RootSpec`` into one unified :class:`ResolvedConfig`.

    Topology resolution decides the batcher:

    * ``n_total == 1`` (scalar pressure, no inter-RE replica-axis list) →
      :class:`SingleRun()`.  Init arrays carry shape ``(K, ...)``.
    * ``n_total >= 2`` → :class:`PmapVmapRuns(n_gpu, n_per_gpu)` with
      ``n_gpu = max(1, len(jax.local_devices()))`` clamped to ``n_total``.
      Init arrays carry shape ``(n_total, K, ...)``; the dispatcher
      reshapes to ``(n_gpu, n_per_gpu, K, ...)`` at consume time.

    Future case "single NS sharded across multiple GPUs" will be a third
    branch keyed on a new batcher type — orthogonal to this dispatcher.

    Args:
        root: Fully validated pydantic config.

    Returns:
        Single :class:`ResolvedConfig` carrying the resolved batcher.

    Raises:
        ValueError: Replica-axis list lengths disagree, ``n_total`` is not
            divisible by the detected device count, or a ``pressure``-flavor
            inter-RE has a scalar ``ensemble.pressure``.
    """
    # Every decision that needs neither a backend nor walkers is made by the
    # plan phase; this function is the materialisation on top of it.  Geometry
    # checks are deferred: the plan may not know ``n_atoms`` (walker-set and
    # restart configs carry it in the data), whereas the branches below always
    # do, and running them in both places would double every warning.
    plan = resolve_plan(root, geometry_checks=False)
    root = plan.root
    n_total = plan.n_total
    n_gpu, n_per_gpu = plan.n_gpu, plan.n_per_gpu
    params_per_run = plan.ensemble_params_per_run

    if n_total == 1:
        # SingleRun (or sharded-single) path.  ``params_per_run`` is
        # empty here per the contract of ``_derive_replica_axes``;
        # reconstruct the scalar dict from the ensemble spec directly
        # so ``ensemble_params_per_run`` always has length 1 in the
        # resolved config.
        ensemble_params = root.ensemble.to_ensemble_params(cohort_index=0)
        resolved = _resolve_single_replica(
            root,
            ensemble_params=ensemble_params,
            shard_n_gpu=root.run.shard_n_gpu,
        )
    else:
        resolved = _resolve_multi_replica(
            root,
            n_total=n_total,
            n_gpu=n_gpu,
            n_per_gpu=n_per_gpu,
            params_per_run=params_per_run,
        )

    _warn_if_pressure_without_volume(resolved)
    return resolved


def _warn_if_pressure_without_volume(resolved: ResolvedConfig) -> None:
    """Warn if a nonzero pressure is set but an initial cell has no volume.

    Non-periodic structures carry a zero cell (or none at all), so the
    ``P * V`` term is 0. The pressure then has no effect on the energies or
    on pressure replica exchange, and the run behaves like NVT.
    """
    has_pressure = any(
        "pressure" in params
        and bool(jnp.any(jnp.asarray(params["pressure"]) != 0))
        for params in resolved.ensemble_params_per_run
        if isinstance(params, dict)
    )
    if not has_pressure:
        return

    cells = resolved.init.initial_cells
    if cells is None:
        logger.warning(
            "A nonzero ensemble pressure is set but the initial walkers "
            "have no cell. P*V is 0, so the pressure has no effect on the "
            "energies or on replica exchange."
        )
        return

    volumes = get_volume(jnp.asarray(cells).reshape(-1, 3, 3))
    n_zero = int(jnp.sum(volumes < 1e-8))
    if n_zero > 0:
        logger.warning(
            "A nonzero ensemble pressure is set but %d of %d initial cells "
            "have zero volume (non-periodic structure?). P*V is 0 for "
            "those walkers, so the pressure has no effect on their "
            "energies or on replica exchange.",
            n_zero,
            int(volumes.shape[0]),
        )

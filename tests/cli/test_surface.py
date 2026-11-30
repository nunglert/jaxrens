"""Slab runs (``surface:``): schema checks, resolver wiring, end-to-end run.

The test system is a small Lennard-Jones fcc(100) slab in reduced units with
a handful of mobile atoms above it, the setup of Yang et al. (2024).
"""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from jaxrens.cli.resolve import resolve
from jaxrens.cli.schema.constraints import MinDistanceConstraintSpec
from jaxrens.cli.schema.root import RootSpec
from jaxrens.surface import in_region, min_distance_to_fixed

NN = float(2 ** (1 / 6))  # LJ nearest-neighbour distance
A_FCC = float(NN * np.sqrt(2))
LAYER = A_FCC / 2
REGION = 2.5


def _write_slab(path, *, symbol="Ar", size=(3, 3, 2)):
    from ase.build import fcc100

    slab = fcc100(symbol, size=size, a=A_FCC, vacuum=0.0, periodic=True)
    pos = slab.get_positions()
    pos[:, 2] -= pos[:, 2].min()
    slab.set_positions(pos)
    cell = slab.get_cell().array.copy()
    cell[2, 2] = pos[:, 2].max() + REGION + 3.0
    slab.set_cell(cell)
    slab.info.clear()
    slab.write(str(path))
    return slab


def _config(tmp_path, **overrides) -> dict:
    slab_file = tmp_path / "slab.extxyz"
    if not slab_file.exists():
        _write_slab(slab_file)
    d = {
        "run": {
            "n_live": 8,
            "max_iterations": 20,
            "n_mcmc_steps": 4,
            "seed": 3,
        },
        "backend": {
            "type": "lj",
            "epsilon": 1.0,
            "sigma": 1.0,
            "cutoff": 2.5,
            "periodic": True,
            "supercell_trafo": [2, 2, 1],
        },
        "surface": {
            "slab_file": str(slab_file),
            "region_height": REGION,
            "lattice": {
                "a": [NN, 0.0, 0.0],
                "b": [0.0, NN, 0.0],
                "layer_spacing": LAYER,
                "registry_offset": [0.5, 0.5],
            },
        },
        "init": {
            "start_species": "18 3",
            "init_distance_criterion": 0.8,
            "random_init_max_n_tries": 2000,
        },
        "constraints": [{"type": "minimum_distance", "d_min": 0.8}],
        "moves": [
            {"type": "gmc", "weight": 2, "n_reflect": 4, "step_size": 0.5},
            {"type": "reinsert", "weight": 1},
            {"type": "lattice_site", "weight": 1},
            {"type": "layer_hop", "weight": 1},
        ],
        "output": {
            "format": "none",
            "working_dir": str(tmp_path / "out"),
            "info_interval": 999,
        },
    }
    for k, v in overrides.items():
        d[k] = v
    return d


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_surface_moves_need_surface(tmp_path):
    d = _config(tmp_path)
    del d["surface"]
    with pytest.raises(ValidationError, match="need a slab run"):
        RootSpec.model_validate(d)


@pytest.mark.parametrize("move", ["volume", "shear", "stretch"])
def test_cell_moves_are_rejected(tmp_path, move):
    d = _config(tmp_path)
    d["moves"] = d["moves"] + [{"type": move}]
    with pytest.raises(ValidationError, match="change the cell"):
        RootSpec.model_validate(d)


def test_start_config_file_is_rejected(tmp_path):
    d = _config(tmp_path, init={"start_config_file": str(tmp_path / "x.xyz")})
    with pytest.raises(ValidationError, match="start_species"):
        RootSpec.model_validate(d)


def test_npt_is_rejected(tmp_path):
    d = _config(tmp_path, ensemble={"type": "npt", "pressure": 0.1})
    with pytest.raises(ValidationError, match="not supported for slab runs"):
        RootSpec.model_validate(d)


def test_lattice_moves_need_the_lattice(tmp_path):
    d = _config(tmp_path)
    del d["surface"]["lattice"]
    root = RootSpec.model_validate(d)
    with pytest.raises(ValueError, match="surface.lattice"):
        resolve(root)


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


@pytest.fixture
def resolved(tmp_path):
    return resolve(RootSpec.model_validate(_config(tmp_path)))


def test_walkers_hold_only_mobile_atoms(resolved):
    init = resolved.init
    assert init.initial_positions.shape == (8, 3, 3)
    assert init.initial_types.shape == (8, 3)
    surface = resolved.surface
    assert surface is not None and surface.n_fixed == 18
    np.testing.assert_allclose(
        np.asarray(init.initial_cells),
        np.broadcast_to(surface.cell, (8, 3, 3)),
    )


def test_initial_walkers_respect_region_and_slab(resolved):
    surface = resolved.surface
    pos = np.asarray(resolved.init.initial_positions)
    inside = in_region(
        pos, surface.normal, surface.period, surface.z_lo, surface.z_hi
    )
    assert bool(np.asarray(inside).all())
    for walker in pos:
        d = float(
            min_distance_to_fixed(
                walker, surface.fixed_positions, surface.cell
            )
        )
        assert d >= 0.8


def test_constraints_see_the_slab_and_add_the_region(resolved):
    names = [d.name for d in resolved.constraint_descriptors]
    assert names == ["minimum_distance", "surface_region"]
    md = resolved.constraint_descriptors[0]
    assert "fixed_positions" in md.build_kwargs  # wrapped with the slab


def test_energies_are_relative_to_the_bare_slab(resolved):
    surface = resolved.surface
    from jaxrens.backends.lj import create_lj

    lj = create_lj(
        epsilon=1.0, sigma=1.0, cutoff=2.5, supercell_trafo=(2, 2, 1)
    )
    cell = jnp.asarray(surface.cell)
    slab = jnp.asarray(surface.fixed_positions)
    e_slab = float(lj(slab, jnp.zeros(18, jnp.int32), cell, 0).energy)
    assert surface.e_ref == pytest.approx(e_slab, rel=1e-5)
    walker = jnp.asarray(resolved.init.initial_positions[0])
    e_full = float(
        lj(
            jnp.concatenate([slab, walker]), jnp.zeros(21, jnp.int32), cell, 0
        ).energy
    )
    assert float(resolved.init.initial_energies[0]) == pytest.approx(
        e_full - e_slab, rel=1e-4, abs=1e-4
    )


def test_move_descriptors_get_the_geometry(resolved):
    by_name = {d.name: d for d in resolved.move_descriptors}
    kw = by_name["lattice_site"].kernel_kwargs
    assert kw["lattice_a"] == pytest.approx((NN, 0.0, 0.0))
    assert kw["max_jump"] >= 1
    hop = by_name["layer_hop"].kernel_kwargs
    assert hop["layer_spacing"] == pytest.approx(LAYER)
    ins = by_name["reinsert"].kernel_kwargs
    assert ins["z_hi"] == pytest.approx(resolved.surface.z_hi)


def test_slab_only_element_joins_the_species_map(tmp_path):
    # Kr adsorbates on an Ar slab: Ar must still get a type code.
    d = _config(
        tmp_path,
        init={"start_species": "36 2", "random_init_max_n_tries": 2000},
    )
    resolved = resolve(RootSpec.model_validate(d))
    assert resolved.init.symbol_map == {0: "Ar", 1: "Kr"}
    assert set(np.asarray(resolved.surface.fixed_types).tolist()) == {0}
    assert set(np.asarray(resolved.init.initial_types).ravel().tolist()) == {1}


def test_min_distance_matrix_supports_sparse_type_codes():
    # Model backends use z-table indices as type codes, e.g. O=7, Cu=28.
    spec = MinDistanceConstraintSpec(
        d_min={"Cu-Cu": 1.7, "Cu-O": 1.3, "O-O": 0.9}
    )
    desc = spec.to_descriptor(symbol_map={28: "Cu", 7: "O"})
    m = np.asarray(desc.build_kwargs["d_min_matrix"])
    assert m.shape == (29, 29)
    assert m[28, 28] == pytest.approx(1.7)
    assert m[7, 28] == m[28, 7] == pytest.approx(1.3)
    assert m[7, 7] == pytest.approx(0.9)
    assert "types" in desc.depends_on


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def _main(argv):
    from jaxrens.cli.cli import main

    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code in (0, None)


def test_run_writes_slab_frames_and_resumes(tmp_path):
    from ase.io import read

    d = _config(
        tmp_path,
        output={
            "format": "extxyz",
            "working_dir": str(tmp_path / "out"),
            "info_interval": 999,
            "traj_interval": 5,
            "checkpoint_interval": 10,
        },
    )
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(d))
    _main(["run", "-c", str(cfg)])

    out = tmp_path / "out"
    meta = json.loads((out / "ns.surface.json").read_text())
    assert meta["n_fixed"] == 18 and meta["n_mobile"] == 3
    assert meta["fixed_composition"] == {"Ar": 18}

    slab = read(str(tmp_path / "slab.extxyz"))
    frames = read(str(out / "ns.traj.extxyz"), ":")
    assert frames
    for frame in frames:
        assert len(frame) == 21
        np.testing.assert_allclose(
            frame.positions[:18], slab.positions, atol=1e-4
        )
        z = frame.positions[18:, 2]
        assert (z >= meta["z_lo"] - 1e-4).all() and (
            z <= meta["z_hi"] + 1e-4
        ).all()

    # Resume from the checkpoint and run further.
    _main(
        ["run", "-c", str(cfg), "--resume", "--set", "run.max_iterations=40"]
    )
    frames2 = read(str(out / "ns.traj.extxyz"), ":")
    assert len(frames2) > len(frames)
    assert max(f.info["iter"] for f in frames2) > max(
        f.info["iter"] for f in frames
    )
    for frame in frames2:
        np.testing.assert_allclose(
            frame.positions[:18], slab.positions, atol=1e-4
        )


# ---------------------------------------------------------------------------
# Replica exchange and ghosts
# ---------------------------------------------------------------------------


def _ghost_config(tmp_path, **overrides) -> dict:
    """3 Ar + 3 ghost (X) slots on the Ar slab; LJ ignores X (epsilon 0)."""
    d = _config(
        tmp_path,
        backend={
            "type": "lj",
            "epsilon": [0.0, 1.0],
            "sigma": [1.0, 1.0],
            "cutoff": 2.5,
            "periodic": True,
            "supercell_trafo": [2, 2, 1],
        },
        init={
            "start_species": "0 3, 18 3",
            "init_distance_criterion": 0.8,
            "random_init_max_n_tries": 3000,
        },
        moves=[
            {"type": "gmc", "weight": 2, "n_reflect": 4, "step_size": 0.4},
            {"type": "reinsert", "weight": 1},
        ],
    )
    d["surface"]["ghost_species"] = "X"
    d.update(overrides)
    return d


def test_pressure_exchange_is_rejected(tmp_path):
    d = _config(
        tmp_path,
        ensemble={"type": "npt", "pressure": [0.1, 0.2]},
        inter_re={"flavor": "pressure"},
    )
    with pytest.raises(ValidationError, match="slab runs"):
        RootSpec.model_validate(d)


def test_semi_grand_pressure_is_rejected(tmp_path):
    d = _ghost_config(
        tmp_path,
        ensemble={
            "type": "semi_grand",
            "chemical_potentials": [0.0, 1.0],
            "pressure": 0.1,
        },
    )
    with pytest.raises(ValidationError, match="pressure must be 0"):
        RootSpec.model_validate(d)


def test_ghost_that_interacts_is_rejected(tmp_path):
    d = _ghost_config(tmp_path)
    d["backend"]["epsilon"] = [1.0, 1.0]  # X interacts like Ar
    with pytest.raises(ValueError, match="ghost_species='X' interacts"):
        resolve(RootSpec.model_validate(d))


def test_ghosts_get_no_distance_floor(tmp_path):
    resolved = resolve(RootSpec.model_validate(_ghost_config(tmp_path)))
    assert resolved.surface.ghost_type == 0
    md = resolved.constraint_descriptors[0]
    matrix = np.asarray(md.build_kwargs["inner_kwargs"]["d_min_matrix"])
    assert matrix[0].max() == 0.0 and matrix[:, 0].max() == 0.0
    assert matrix[1, 1] == pytest.approx(0.8)
    assert "types" in md.depends_on


def test_species_columns_must_cover_every_type_code(tmp_path):
    # Two columns would miss nothing here, but three name a species that
    # does not exist.
    d = _ghost_config(
        tmp_path,
        inter_re={
            "flavor": "xrens",
            "composition_targets": [[3, 3, 0], [1, 5, 0]],
        },
    )
    with pytest.raises(ValueError, match="3 column"):
        resolve(RootSpec.model_validate(d))


def test_xrens_replicas_start_at_their_targets(tmp_path):
    d = _ghost_config(
        tmp_path,
        inter_re={
            "flavor": "xrens",
            "composition_targets": [[5, 1], [3, 3], [1, 5]],
        },
    )
    resolved = resolve(RootSpec.model_validate(d))
    types = np.asarray(resolved.init.initial_types)  # (n_total, K, N)
    assert types.shape[:2] == (3, 8)
    for r, n_ar in enumerate((1, 3, 5)):
        assert ((types[r] == 1).sum(axis=1) == n_ar).all()
    assert resolved.surface is not None


def test_scoped_morph_only_changes_scoped_atoms():
    from jaxrens.backends.base import BackendResult
    from jaxrens.sampling.moves.alchemical import build_morph_kernel
    from jaxrens.state.mc_state import MCState

    class Flat:
        def __call__(self, positions, types, cell, mx, ensemble_params=None):
            return BackendResult(energy=jnp.zeros((), positions.dtype))

    types = jnp.array(
        [0, 2, 2, 1, 0], jnp.int32
    )  # scope {0, 2}; 1 is slab-like
    state = MCState(
        positions=jnp.zeros((5, 3)),
        types=types,
        energy=jnp.asarray(0.0),
        cell=jnp.eye(3) * 5.0,
        step_size=jnp.asarray(0.1),
        step_sizes=jnp.array([0.1]),
        n_accepted=jnp.zeros(1, jnp.int32),
        n_proposed=jnp.zeros(1, jnp.int32),
        max_neighbor_count=jnp.asarray(0, jnp.int32),
        overflow=jnp.asarray(False),
        ensemble_params={},
    )
    step = build_morph_kernel(Flat(), n_species=3, species=(0, 2))
    import jax

    keys = jax.random.split(jax.random.key(0), 200)
    new, info = jax.vmap(lambda k: step(k, state, 1.0))(keys)
    new_types = np.asarray(new.types)
    assert np.asarray(info.accepted).all()
    assert (new_types[:, 3] == 1).all()  # out of scope: never touched
    assert set(np.unique(new_types)) <= {0, 1, 2}
    changed = (new_types != np.asarray(types)).sum(axis=1)
    assert (changed == 1).all()


def test_writer_drops_ghosts():
    from jaxrens.io.trajectory import SurfaceTrajectoryWriter
    from jaxrens.state.walker import WalkerState

    class Capture:
        def write_dead_point(self, iteration, walker, energy, cull_rank=None):
            self.walker = walker

    inner = Capture()
    w = SurfaceTrajectoryWriter(
        inner, np.zeros((2, 3)), np.array([1, 1]), ghost_type=0
    )
    walker = WalkerState(
        positions=jnp.arange(9.0).reshape(3, 3),
        types=jnp.array([0, 1, 0], jnp.int32),
        energy=jnp.asarray(-1.0),
        cell=jnp.eye(3),
        n_atoms=3,
    )
    w.write_dead_point(1, walker, -1.0)
    assert np.asarray(inner.walker.types).tolist() == [1, 1, 1]
    np.testing.assert_allclose(
        np.asarray(inner.walker.positions)[2], [3, 4, 5]
    )


@pytest.mark.parametrize("flavor", ["semi_grand", "xrens"])
def test_replica_exchange_runs_end_to_end(tmp_path, flavor):
    from ase.io import read

    inter_re = {"flavor": flavor, "re_interval": 1}
    moves = None
    if flavor == "semi_grand":
        inter_re["chemical_potentials"] = [[0.0, -10.0], [0.0, 2.0]]
        moves = _ghost_config(tmp_path)["moves"] + [
            {"type": "alchemical_morph", "species": ["Ar", "X"], "weight": 1}
        ]
    else:
        inter_re["composition_targets"] = [[5, 1], [1, 5]]
    d = _ghost_config(
        tmp_path,
        inter_re=inter_re,
        termination=[{"type": "iteration", "max_iterations": 15}],
        output={
            "format": "extxyz",
            "working_dir": str(tmp_path / "out"),
            "info_interval": 999,
            "traj_interval": 5,
        },
    )
    if moves is not None:
        d["moves"] = moves
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(d))
    _main(["run", "-c", str(cfg)])

    out = tmp_path / "out"
    meta = json.loads((out / "ns.surface.json").read_text())
    assert meta["ghost_type"] == 0 and meta["n_mobile"] == 6
    slab = read(str(tmp_path / "slab.extxyz"))
    for r in range(2):
        frames = read(str(out / f"ns.run{r:02d}.traj.extxyz"), ":")
        assert frames
        for frame in frames:
            assert "X" not in frame.get_chemical_symbols()
            np.testing.assert_allclose(
                frame.positions[:18], slab.positions, atol=1e-4
            )
            if flavor == "xrens":
                assert len(frame) == 18 + (1, 5)[r]


def test_species_swap_supports_sparse_type_codes():
    # z-table backends: O=8 -> code 1, Cu=29 -> code 2 (code 0 = C unused).
    from jaxrens.cli.schema.moves import SpeciesSwapMoveSpec

    symbol_map = {1: "O", 2: "Cu"}
    kw = (
        SpeciesSwapMoveSpec()
        .to_descriptor(symbol_map=symbol_map)
        .kernel_kwargs
    )
    assert kw["n_species"] == 3
    scoped = SpeciesSwapMoveSpec(species=["Cu", "O"]).to_descriptor(
        symbol_map=symbol_map
    )
    # Building the kernel validates the codes against n_species.
    scoped.build_kernel(None, **scoped.kernel_kwargs)


def test_canonical_slab_run_accepts_sparse_type_codes(tmp_path):
    from jaxrens.cli.resolve import _check_species_columns

    root = RootSpec.model_validate(_config(tmp_path))
    _check_species_columns(root, {1: "O", 2: "Cu"})  # no columns: no error
    d = _ghost_config(
        tmp_path,
        inter_re={"flavor": "xrens", "composition_targets": [[3, 3], [1, 5]]},
    )
    with pytest.raises(ValueError, match="contiguous type codes"):
        _check_species_columns(RootSpec.model_validate(d), {1: "O", 2: "Cu"})

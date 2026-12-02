"""``output.rejected_proposals`` from YAML to the ``.rejected.extxyz`` files."""

from __future__ import annotations

import ase.io
import numpy as np
import pydantic
import pytest
from ase import Atoms

from jaxrens.cli import resolve as _r
from jaxrens.cli.resolve import _check_rejected_proposals, resolve
from jaxrens.cli.schema import RootSpec
from jaxrens.sampling.rejected import ProposalRecorder
from tests._layered import LI
from tests._layered import graphite as _graphite

MAX_EXCESS = 3.0  # per atom: ~117 per 39-atom cell
JUMPS = {"gallery_hop_Li", "layer_slide_C", "stacking_shift_3"}


def _walkers(path, n_live):
    pos, typ, cell = _graphite([3.35, 3.35], li_per_gallery=(3,))
    symbols = ["Li" if t == LI else "C" for t in typ]
    rng = np.random.default_rng(0)
    frames = [
        Atoms(
            symbols,
            positions=pos + 0.02 * rng.standard_normal(pos.shape),
            cell=cell,
            pbc=True,
        )
        for _ in range(n_live)
    ]
    ase.io.write(path, frames)
    return path


def _config(tmp_path, pressure, *, rejected=None, n_live=8):
    rejected = (
        {"max_excess_per_atom": MAX_EXCESS} if rejected is None else rejected
    )
    layered = {"host_species": ["C"], "in_plane_repeats": [3, 3]}
    return {
        "run": {
            "n_live": n_live,
            "max_iterations": 12,
            "n_mcmc_steps": 5,
            "n_extra": 2,
            "seed": 0,
        },
        "moves": [
            {"type": "single_atom", "species": ["Li"], "step_size": 0.1},
            {"type": "gallery_hop", "species": ["Li"], **layered},
            {
                "type": "layer_slide",
                "species": ["C"],
                "subdivisions": 3,
                **layered,
            },
            {
                "type": "layer_slide",
                "species": ["C"],
                "subdivisions": 0,
                **layered,
            },
            {"type": "stacking_shift", "subdivisions": 3, **layered},
        ],
        "backend": {
            "type": "lj",
            "epsilon": 1.0,
            "sigma": 1.42 / 2 ** (1 / 6),
            "cutoff": 3.0,
            "periodic": True,
        },
        "ensemble": {
            "type": "npt",
            "pressure": pressure,
            "pressure_units": "eva3",
        },
        "init": {
            "start_walker_set": str(_walkers(tmp_path / "w.extxyz", n_live)),
            "random_initialise_pos": False,
            "random_initialise_cell": False,
            "start_energy_ceiling_per_atom": 1e9,
        },
        "cell": {
            "max_volume_per_atom": 1e3,
            "min_volume_per_atom": 0.1,
            "min_aspect_ratio": 0.3,
            "restrict_c_in_plane": True,
        },
        "output": {
            "format": "extxyz",
            "working_dir": str(tmp_path / "out"),
            "traj_interval": 1,
            "info_interval": 999,
            "snapshot_interval": 999,
            "checkpoint_interval": 999,
            "rejected_proposals": rejected,
        },
    }


def _check_frames(path, batch_interval=None, single=True):
    frames = ase.io.read(path, ":")
    assert frames
    for a in frames:
        assert a.info["move"] in JUMPS
        assert 0 <= a.info["excess"] < MAX_EXCESS * len(a)
        assert a.info["excess_per_atom"] == pytest.approx(
            a.info["excess"] / len(a)
        )
        assert a.info["excess"] == pytest.approx(
            a.info["ns_energy"] - a.info["emax"]
        )
        assert a.info["n_eligible"] >= 1
        assert a.get_chemical_symbols().count("Li") == 3
        if a.info["batch"]:
            assert (a.info["iter"] + 1) % batch_interval == 0
        else:
            assert a.info["single"]
        assert not a.info["single"] or single
    iters = [a.info["iter"] for a in frames]
    assert iters == sorted(iters)
    singles = [a.info["iter"] for a in frames if a.info["single"]]
    assert singles == sorted(set(singles))
    assert max(iters.count(i) for i in iters) <= (batch_interval or 1)
    return frames


class TestSchema:
    def test_resolves_to_a_recorder(self, tmp_path):
        cfg = _config(
            tmp_path,
            0.0,
            rejected={"max_excess_per_atom": 2.0, "moves": ["layer_slide_C"]},
        )
        resolved = resolve(RootSpec.model_validate(cfg))
        assert resolved.output.rejected_proposals == ProposalRecorder(
            max_excess_per_atom=2.0, moves=("layer_slide_C",)
        )

    def test_off_by_default(self, tmp_path):
        cfg = _config(tmp_path, 0.0)
        del cfg["output"]["rejected_proposals"]
        resolved = resolve(RootSpec.model_validate(cfg))
        assert resolved.output.rejected_proposals is None

    def test_batch_interval(self, tmp_path):
        rejected = {
            "max_excess_per_atom": 2.0,
            "single": False,
            "batch_interval": 5,
        }
        cfg = _config(tmp_path, 0.0, rejected=rejected)
        resolved = resolve(RootSpec.model_validate(cfg))
        assert resolved.output.rejected_proposals == ProposalRecorder(
            max_excess_per_atom=2.0, single=False, batch_interval=5
        )

    def test_batch_interval_follows_interval_units(self, tmp_path):
        # Same units as traj_interval: n_live / n_cull = 8 iterations per
        # walker sweep.
        cfg = _config(
            tmp_path,
            0.0,
            rejected={"max_excess_per_atom": 2.0, "batch_interval": 0.5},
        )
        cfg["interval_units"] = "per_walker"
        cfg["output"]["traj_interval"] = 0.25
        resolved = resolve(RootSpec.model_validate(cfg))
        assert resolved.output.traj_interval == 2
        assert resolved.output.rejected_proposals.batch_interval == 4

        cfg["interval_units"] = "absolute"
        cfg["output"]["rejected_proposals"]["batch_interval"] = 4
        resolved = resolve(RootSpec.model_validate(cfg))
        assert resolved.output.rejected_proposals.batch_interval == 4

    @pytest.mark.parametrize(
        "bad",
        [
            {"batch_interval": 0},
            {"batch_interval": -0.5},
            {"single": False},
        ],
    )
    def test_bad_modes(self, tmp_path, bad):
        rejected = {"max_excess_per_atom": 2.0, **bad}
        cfg = _config(tmp_path, 0.0, rejected=rejected)
        with pytest.raises(pydantic.ValidationError):
            RootSpec.model_validate(cfg)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_max_excess_must_be_positive(self, tmp_path, bad):
        cfg = _config(tmp_path, 0.0, rejected={"max_excess_per_atom": bad})
        with pytest.raises(pydantic.ValidationError):
            RootSpec.model_validate(cfg)

    def test_move_that_cannot_record(self, tmp_path):
        cfg = _config(
            tmp_path,
            0.0,
            rejected={"max_excess_per_atom": 1.0, "moves": ["single_atom_Li"]},
        )
        with pytest.raises(ValueError, match="does not record"):
            resolve(RootSpec.model_validate(cfg))

    def test_no_recording_move(self, tmp_path):
        cfg = _config(tmp_path, 0.0)
        cfg["moves"] = [cfg["moves"][0], cfg["moves"][3]]
        with pytest.raises(ValueError, match="no move records"):
            resolve(RootSpec.model_validate(cfg))

    def test_sharded_population_is_rejected(self, tmp_path):
        resolved = resolve(RootSpec.model_validate(_config(tmp_path, 0.0)))
        with pytest.raises(ValueError, match="shard_n_gpu"):
            _check_rejected_proposals(
                resolved.output, resolved.move_descriptors, shard_n_gpu=2
            )


class TestRuns:
    def test_single_run_writes_its_file(self, tmp_path):
        from jaxrens.cli.cli import _run_single

        resolved = resolve(RootSpec.model_validate(_config(tmp_path, 0.0)))
        _run_single(resolved)
        _check_frames(tmp_path / "out" / "ns.rejected.extxyz")

    @pytest.mark.parametrize("single", [False, True])
    def test_batch_writes_several_frames_of_one_iteration(
        self, tmp_path, single
    ):
        from jaxrens.cli.cli import _run_single

        rejected = {
            "max_excess_per_atom": MAX_EXCESS,
            "single": single,
            "batch_interval": 3,
        }
        cfg = _config(tmp_path, 0.0, rejected=rejected)
        # Longer chains: several eligible proposals in one iteration.
        cfg["run"].update(n_mcmc_steps=30, n_extra=4)
        _run_single(resolve(RootSpec.model_validate(cfg)))
        frames = _check_frames(
            tmp_path / "out" / "ns.rejected.extxyz",
            batch_interval=3,
            single=single,
        )
        iters = [a.info["iter"] for a in frames]
        assert max(iters.count(i) for i in iters) > 1
        off_batch = [a for a in frames if not a.info["batch"]]
        assert bool(off_batch) == single

    def test_two_pressures_write_one_file_each(self, tmp_path, monkeypatch):
        from jaxrens.cli.run import run_multi_gpu_from_config

        monkeypatch.setattr(_r, "_local_device_count", lambda: 1)
        cfg = _config(tmp_path, [0.0, 0.01])
        resolved = resolve(RootSpec.model_validate(cfg))
        run_multi_gpu_from_config(resolved)
        for r in (0, 1):
            _check_frames(tmp_path / "out" / f"ns.run{r:02d}.rejected.extxyz")

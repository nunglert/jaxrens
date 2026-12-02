"""Recording of proposals rejected by the NS energy contour.

Jump moves (gallery_hop, layer_slide, stacking_shift) expose the
configuration they proposed.  With a ``ProposalRecorder`` the MWG wrapper
marks a proposal *eligible* when it was rejected only because its energy
is above the contour, by less than ``max_excess_per_atom`` per atom, and
comes from a
selected move.  ``ns_step`` keeps one eligible proposal per iteration,
drawn uniformly, and the callback writes it to its own extxyz file.
"""

import ase.io
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.backends.lj import create_lj
from jaxrens.sampling.batch_descriptor import SingleRun, VmapRuns
from jaxrens.sampling.move_kernel import MoveKernel
from jaxrens.sampling.moves import single_atom
from jaxrens.sampling.moves.layered_moves import (
    build_gallery_hop_kernel,
    build_layer_slide_kernel,
    build_stacking_shift_kernel,
    make_sheet_id_initializer,
)
from jaxrens.sampling.mwg import build_mwg
from jaxrens.sampling.rejected import ProposalRecorder
from tests._layered import LI, C
from tests._layered import graphite as _graphite

SHEET_ID = {"sheet_id": (jnp.ndarray, make_sheet_id_initializer((C,)))}


def _backend():
    # C-C minimum at the bond length, Li-Li repulsive: jumps of the full
    # gallery's Li and of the sheets change the energy.
    return create_lj(
        epsilon=(1.0, 1.0), sigma=(1.42 / 2 ** (1 / 6), 3.0), cutoff=3.0
    )


def _moves(n_atoms):
    hop = MoveKernel(
        name="gallery_hop_Li",
        build_kernel=build_gallery_hop_kernel,
        kernel_kwargs=dict(
            species=(LI,), host_codes=(C,), n_sheets=2, in_plane_repeats=(3, 3)
        ),
        extra_state_fields=SHEET_ID,
        step_size=0.05,
        adaptive=False,
        records_proposal=True,
    )
    local = MoveKernel(
        name="single_atom_Li",
        build_kernel=single_atom.build_kernel,
        kernel_kwargs={"species": (LI,)},
        step_size=0.1,
    )
    slide = MoveKernel(
        name="layer_slide_C",
        build_kernel=build_layer_slide_kernel,
        kernel_kwargs=dict(
            species=(C,),
            host_codes=(C,),
            n_sheets=2,
            in_plane_repeats=(3, 3),
            subdivisions=3,
            slide_host=True,
        ),
        extra_state_fields=SHEET_ID,
        step_size=0.02,
        adaptive=False,
        records_proposal=True,
    )
    slide_cont = MoveKernel(
        name="layer_slide_C_continuous",
        build_kernel=build_layer_slide_kernel,
        kernel_kwargs=dict(
            species=(C,),
            host_codes=(C,),
            n_sheets=2,
            in_plane_repeats=(3, 3),
            subdivisions=0,
            slide_host=True,
        ),
        extra_state_fields=SHEET_ID,
        step_size=0.02,
        records_proposal=True,
    )
    shift = MoveKernel(
        name="stacking_shift_3",
        build_kernel=build_stacking_shift_kernel,
        kernel_kwargs=dict(
            host_codes=(C,),
            n_sheets=2,
            in_plane_repeats=(3, 3),
            subdivisions=3,
            n_atoms=n_atoms,
            max_vol_per_atom=1e4,
            min_vol_per_atom=0.1,
            min_aspect=0.5,
            restrict_c_in_plane=True,
        ),
        extra_state_fields=SHEET_ID,
        step_size=0.02,
        adaptive=False,
        records_proposal=True,
    )
    return [hop, local, slide, slide_cont, shift]


def _bilayer():
    pos, typ, cell = _graphite([3.35, 3.35], li_per_gallery=(3,))
    return pos, typ, cell


# ---------------------------------------------------------------------------
# Kernels expose their proposal
# ---------------------------------------------------------------------------


class TestKernelsExposeProposal:
    """A rejected jump keeps the walker but reports what it proposed."""

    def _state(self, moves):
        pos, typ, cell = _bilayer()
        init_fn, _, _ = build_mwg(_backend(), moves)
        return init_fn(
            jnp.asarray(pos), jnp.asarray(typ), 0.0, jnp.asarray(cell)
        )

    @pytest.mark.parametrize("index", [0, 2, 4])
    def test_rejected_jump_reports_its_proposal(self, index):
        moves = _moves(48)
        state = self._state(moves)
        desc = moves[index]
        raw = desc.build_kernel(_backend(), **desc.kernel_kwargs)
        state = state.set(step_size=jnp.asarray(desc.step_size))
        new, info = raw(jax.random.key(3), state, -jnp.inf)

        assert not bool(info.accepted)
        np.testing.assert_array_equal(new.positions, state.positions)
        np.testing.assert_array_equal(new.cell, state.cell)
        moved = not np.allclose(
            info.proposal_positions, state.positions
        ) or not np.allclose(info.proposal_cell, state.cell)
        assert moved
        expected = _backend()(
            info.proposal_positions,
            state.types,
            info.proposal_cell,
            state.max_neighbors,
        ).energy
        np.testing.assert_allclose(info.proposal_energy, expected, rtol=1e-6)
        assert info.proposal_valid.dtype == jnp.bool_


# ---------------------------------------------------------------------------
# build_mwg with a recorder
# ---------------------------------------------------------------------------


class TestMwgRecorder:
    def _setup(self, recorder):
        pos, typ, cell = _bilayer()
        moves = _moves(len(typ))
        init_fn, _, per_move = build_mwg(_backend(), moves, recorder=recorder)
        state = init_fn(
            jnp.asarray(pos), jnp.asarray(typ), 0.0, jnp.asarray(cell)
        )
        energy = _backend()(state.positions, state.types, state.cell, 0)
        return moves, per_move, state.set(energy=energy.energy)

    def test_without_recorder_info_carries_no_proposal(self):
        _, per_move, state = self._setup(None)
        _, info = per_move[2](state, jax.random.key(0), 1e12)
        assert info.proposal_positions is None
        assert info.proposal_eligible is None

    def _sample(self, per_move, idx, state, constraint, n=64):
        keys = jax.random.split(jax.random.key(1), n)
        return jax.vmap(lambda k: per_move[idx](state, k, constraint))(keys)

    def test_eligible_means_energy_rejected_within_max_excess(self):
        pos, typ, cell = _bilayer()
        # First pass: the spread of proposal energies above the contour.
        _, per_move, state = self._setup(
            ProposalRecorder(
                moves=("layer_slide_C",), max_excess_per_atom=np.inf
            )
        )
        constraint = state.energy - 1.0
        _, info = self._sample(per_move, 2, state, constraint)
        excess = np.asarray(info.proposal_energy - constraint)
        n_atoms = len(typ)
        max_excess_per_atom = float(np.median(excess)) / n_atoms

        _, per_move, state = self._setup(
            ProposalRecorder(
                moves=("layer_slide_C",),
                max_excess_per_atom=max_excess_per_atom,
            )
        )
        _, info = self._sample(per_move, 2, state, constraint)
        excess = np.asarray(info.proposal_energy - constraint)
        expected = (
            ~np.asarray(info.accepted)
            & (np.asarray(info.reject_reason) == 1)
            & np.asarray(info.proposal_valid)
            & (excess < max_excess_per_atom * n_atoms)
        )
        np.testing.assert_array_equal(info.proposal_eligible, expected)
        assert 0 < expected.sum() < expected.size

    def test_accepted_proposals_are_not_eligible(self):
        _, per_move, state = self._setup(
            ProposalRecorder(
                moves=("layer_slide_C",), max_excess_per_atom=np.inf
            )
        )
        _, info = self._sample(per_move, 2, state, 1e12)
        assert np.asarray(info.accepted).all()
        assert not np.asarray(info.proposal_eligible).any()

    def test_unselected_and_non_recording_moves_are_never_eligible(self):
        _, per_move, state = self._setup(
            ProposalRecorder(
                moves=("layer_slide_C",), max_excess_per_atom=np.inf
            )
        )
        constraint = state.energy - 1.0
        for idx in (0, 1, 3, 4):
            _, info = self._sample(per_move, idx, state, constraint, n=16)
            assert not np.asarray(info.proposal_eligible).any()

    def test_default_selects_recording_jump_moves(self):
        moves = _moves(48)
        recorder = ProposalRecorder(max_excess_per_atom=1.0)
        assert recorder.selected(moves) == (True, False, True, False, True)

    def test_unknown_move_name_is_an_error(self):
        with pytest.raises(ValueError, match="nope"):
            ProposalRecorder(
                moves=("nope",), max_excess_per_atom=1.0
            ).selected(_moves(48))

    def test_move_that_cannot_record_is_an_error(self):
        with pytest.raises(ValueError, match="single_atom_Li"):
            ProposalRecorder(
                moves=("single_atom_Li",), max_excess_per_atom=1.0
            ).selected(_moves(48))

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_max_excess_must_be_positive(self, bad):
        with pytest.raises(ValueError, match="max_excess_per_atom"):
            ProposalRecorder(max_excess_per_atom=bad)


# ---------------------------------------------------------------------------
# ns_step / run_ns
# ---------------------------------------------------------------------------


class _Collect:
    def __init__(self):
        self.infos = []

    def on_iteration(self, iteration, ns_state, info):
        self.infos.append(
            {
                "emax": np.asarray(info["emax"]),
                "rejected": jax.tree.map(
                    np.asarray, info.get("rejected_proposal")
                ),
            }
        )


def _run(recorder, n_iter=40, seed=0):
    from jaxrens.sampling.nested_sampling import run_ns

    backend = _backend()
    pos, typ, cell = _bilayer()
    n_live = 8
    rng = np.random.default_rng(0)
    positions = pos + 0.02 * rng.standard_normal((n_live, *pos.shape))
    cells = np.broadcast_to(cell, (n_live, 3, 3))
    moves = _moves(len(typ))
    init_fn, step_fn, _ = build_mwg(backend, moves, recorder=recorder)
    types = jnp.asarray(typ)
    energies = jax.vmap(lambda p, c: backend(p, types, c, 0).energy)(
        jnp.asarray(positions), jnp.asarray(cells)
    )
    collect = _Collect()
    result = run_ns(
        positions=jnp.asarray(positions),
        types=types,
        energies=energies,
        cells=jnp.asarray(cells),
        init_fn=init_fn,
        step_fn=step_fn,
        rng_key=jax.random.key(seed),
        max_iterations=n_iter,
        n_mcmc_steps=10,
        n_extra=3,
        move_descriptors=moves,
        callbacks=[collect],
    )
    return result, collect.infos, moves


class TestNsStep:
    MAX_EXCESS = 1.5  # per atom: ~58 per 39-atom cell

    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls):
        recorder = ProposalRecorder(max_excess_per_atom=cls.MAX_EXCESS)
        return _run(recorder), _run(None)

    def test_recording_does_not_change_the_sampling(self, runs):
        # Same draws, same accept/reject decisions.  Only the last float32
        # bits may differ: XLA fuses the step differently when the
        # proposals are kept.
        (res_on, infos_on, _), (res_off, infos_off, _) = runs
        np.testing.assert_allclose(
            [i["emax"] for i in infos_on],
            [i["emax"] for i in infos_off],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            res_on["positions"], res_off["positions"], atol=1e-5
        )
        assert all(i["rejected"] is None for i in infos_off)

    def test_recorded_proposals_are_just_above_the_contour(self, runs):
        (_, infos, moves), _ = runs
        selected = ProposalRecorder(max_excess_per_atom=1.0).selected(moves)
        backend = _backend()
        found = [i for i in infos if bool(i["rejected"]["found"])]
        assert len(found) > len(infos) // 2
        for i in found:
            rej = i["rejected"]
            energy = backend(
                jnp.asarray(rej["positions"]),
                jnp.asarray(rej["types"]),
                jnp.asarray(rej["cell"]),
                0,
            ).energy
            # float32, summed in another order than inside the jitted step
            np.testing.assert_allclose(rej["energy"], energy, rtol=1e-4)
            assert rej["energy"] >= i["emax"]
            n_atoms = len(rej["types"])
            assert rej["energy"] - i["emax"] < self.MAX_EXCESS * n_atoms
            assert selected[int(rej["move_idx"])]
            assert int(rej["n_eligible"]) >= 1

    def test_no_eligible_proposal_reports_not_found(self):
        recorder = ProposalRecorder(max_excess_per_atom=1e-30)
        _, infos, _ = _run(recorder, n_iter=5)
        assert not any(bool(i["rejected"]["found"]) for i in infos)
        assert all(int(i["rejected"]["n_eligible"]) == 0 for i in infos)


# ---------------------------------------------------------------------------
# Callback + writer
# ---------------------------------------------------------------------------


def _fake_info(n_runs, found, iteration_energy=1.0):
    pos, typ, cell = _bilayer()
    n = len(typ)
    rej = {
        "found": np.asarray(found, dtype=bool),
        "n_eligible": np.asarray([3 if f else 0 for f in found], np.int32),
        "positions": np.broadcast_to(pos, (n_runs, n, 3)).copy(),
        "types": np.broadcast_to(typ, (n_runs, n)).copy(),
        "cell": np.broadcast_to(cell, (n_runs, 3, 3)).copy(),
        "energy": np.full(n_runs, iteration_energy + 0.5),
        "move_idx": np.full(n_runs, 2, np.int32),
    }
    return {
        "emax": np.full(n_runs, iteration_energy),
        "rejected_proposal": rej,
        "_batcher": VmapRuns(n_runs=n_runs),
    }


class TestCallback:
    def _callback(self, tmp_path, n_runs, interval=2, mode="w", restart=0):
        from jaxrens.cli.monitor import RejectedProposalCallback
        from jaxrens.io.trajectory import RejectedProposalWriter

        writers = [
            RejectedProposalWriter(
                tmp_path / f"ns.run{r:02d}.rejected.extxyz",
                {C: "C", LI: "Li"},
                mode=mode,
                restart_iteration=restart,
            )
            for r in range(n_runs)
        ]
        names = [m.name for m in _moves(48)]
        return RejectedProposalCallback(writers, names, interval=interval)

    def test_writes_found_proposals_at_the_interval(self, tmp_path):
        cb = self._callback(tmp_path, 2)
        for it in range(6):
            cb.on_iteration(it, None, _fake_info(2, [True, it != 2]))
        cb.on_finish(None)

        run0 = ase.io.read(tmp_path / "ns.run00.rejected.extxyz", ":")
        run1 = ase.io.read(tmp_path / "ns.run01.rejected.extxyz", ":")
        assert [a.info["iter"] for a in run0] == [0, 2, 4]
        assert [a.info["iter"] for a in run1] == [0, 4]
        a = run0[0]
        assert a.info["move"] == "layer_slide_C"
        assert a.info["ns_energy"] == pytest.approx(1.5)
        assert a.info["emax"] == pytest.approx(1.0)
        assert a.info["excess"] == pytest.approx(0.5)
        assert a.info["excess_per_atom"] == pytest.approx(0.5 / len(a))
        assert a.info["n_eligible"] == 3
        assert a.get_chemical_symbols().count("Li") == 3

    def test_single_run_info(self, tmp_path):
        cb = self._callback(tmp_path, 1, interval=1)
        info = _fake_info(1, [True])
        info = {
            "emax": info["emax"][0],
            "rejected_proposal": jax.tree.map(
                lambda x: x[0], info["rejected_proposal"]
            ),
            "_batcher": SingleRun(),
        }
        cb.on_iteration(0, None, info)
        assert (
            len(ase.io.read(tmp_path / "ns.run00.rejected.extxyz", ":")) == 1
        )

    def test_restart_drops_frames_past_the_checkpoint(self, tmp_path):
        cb = self._callback(tmp_path, 1, interval=1)
        for it in range(5):
            cb.on_iteration(it, None, _fake_info(1, [True]))
        cb = self._callback(tmp_path, 1, interval=1, mode="a", restart=3)
        cb.on_iteration(3, None, _fake_info(1, [True]))
        frames = ase.io.read(tmp_path / "ns.run00.rejected.extxyz", ":")
        assert [a.info["iter"] for a in frames] == [0, 1, 2, 3]

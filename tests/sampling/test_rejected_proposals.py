"""Recording of proposals rejected by the NS energy contour.

Jump moves (gallery_hop, layer_slide, stacking_shift) expose the
configuration they proposed.  With a ``ProposalRecorder`` the MWG wrapper
marks a proposal *eligible* when it was rejected only because its energy
is above the contour, by less than ``max_excess_per_atom`` per atom, and
comes from a
selected move.  ``ns_step`` draws ``K`` eligible proposals per iteration,
uniformly without replacement, and the callback writes the first one
every ``traj_interval`` iterations (``single``) and/or all of every
``K``-th iteration's (``batch_interval = K``) to their own extxyz file.
"""

import ase.io
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.backends.lj import create_lj
from jaxrens.sampling.base import MoveInfo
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
from jaxrens.sampling.rejected import (
    ProposalRecorder,
    draw_proposals,
    empty_reservoir,
    update_reservoir,
)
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

    @pytest.mark.parametrize("bad", [0, -2])
    def test_batch_interval_must_be_positive(self, bad):
        with pytest.raises(ValueError, match="batch_interval"):
            ProposalRecorder(max_excess_per_atom=1.0, batch_interval=bad)

    def test_something_must_be_kept(self):
        with pytest.raises(ValueError, match="nothing to keep"):
            ProposalRecorder(max_excess_per_atom=1.0, single=False)

    @pytest.mark.parametrize(
        "single, batch_interval, n_slots",
        [(True, None, 1), (False, 4, 4), (True, 4, 4)],
    )
    def test_info_carries_one_slot_per_draw(
        self, single, batch_interval, n_slots
    ):
        _, per_move, state = self._setup(
            ProposalRecorder(
                max_excess_per_atom=1.0,
                single=single,
                batch_interval=batch_interval,
            )
        )
        for idx in (0, 1):
            _, info = per_move[idx](state, jax.random.key(0), 1e12)
            assert info.proposal_slots.shape == (n_slots,)


# ---------------------------------------------------------------------------
# Reservoirs and the draw over chains
# ---------------------------------------------------------------------------


def _offer_all(eligible, n_slots, key):
    """Run one chain's reservoir over a sequence of offered proposals.

    Proposal ``i`` carries ``i`` as its energy, so the draw can be traced
    back to it.
    """
    blank = MoveInfo(accepted=False, log_likelihood=0.0, n_evaluations=0)
    template = type(
        "W",
        (),
        {
            "positions": jnp.zeros((2, 3)),
            "cell": jnp.zeros((3, 3)),
            "types": jnp.zeros(2, jnp.int32),
            "energy": jnp.zeros(()),
        },
    )
    reservoir = empty_reservoir(template, n_slots)

    def body(res, x):
        i, ok, k = x
        info = blank._replace(
            proposal_positions=jnp.zeros((2, 3)),
            proposal_cell=jnp.zeros((3, 3)),
            proposal_energy=i.astype(jnp.float32),
            proposal_eligible=ok,
        )
        return update_reservoir(res, info, jnp.zeros(2, jnp.int32), k), None

    n = len(eligible)
    xs = (jnp.arange(n), jnp.asarray(eligible), jax.random.split(key, n))
    return jax.lax.scan(body, reservoir, xs)[0]


class TestReservoirDraw:
    # Three chains seeing 1, 6 and 0 eligible proposals among 9 offered;
    # proposal ids are offset per chain so that they are all distinct.
    ELIGIBLE = (
        [False] * 4 + [True] + [False] * 4,
        [True, False, True, True, False, True, True, True, False],
        [False] * 9,
    )

    def _draw(self, n_slots, key):
        k_res, k_draw = jax.random.split(key)
        res = jax.vmap(lambda e, k: _offer_all(e, n_slots, k))(
            jnp.asarray(self.ELIGIBLE), jax.random.split(k_res, 3)
        )
        res["energy"] = res["energy"] + 100.0 * jnp.arange(3)[:, None]
        return draw_proposals(res, k_draw)

    def test_counts_and_filled(self):
        out = self._draw(4, jax.random.key(0))
        assert int(out["n_eligible"]) == 7
        np.testing.assert_array_equal(out["filled"], [True] * 4)
        out = self._draw(9, jax.random.key(0))
        np.testing.assert_array_equal(out["filled"], [True] * 7 + [False] * 2)

    def test_no_repeats_and_only_eligible(self):
        eligible_ids = {
            100 * c + i
            for c, row in enumerate(self.ELIGIBLE)
            for i, ok in enumerate(row)
            if ok
        }
        for seed in range(20):
            out = self._draw(4, jax.random.key(seed))
            ids = [int(e) for e in np.asarray(out["energy"])]
            assert len(set(ids)) == 4
            assert set(ids) <= eligible_ids

    def test_every_eligible_proposal_equally_likely(self):
        n_trials, n_slots = 4000, 3
        outs = jax.vmap(lambda k: self._draw(n_slots, k))(
            jax.random.split(jax.random.key(1), n_trials)
        )
        ids, counts = np.unique(
            np.asarray(outs["energy"]).astype(int), return_counts=True
        )
        assert len(ids) == 7
        # Each of the 7 is drawn with probability 3/7.
        expected = n_trials * n_slots / 7
        np.testing.assert_allclose(counts, expected, rtol=0.08)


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
                    np.asarray, info.get("rejected_proposals")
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
        _check_proposals(infos, moves, self.MAX_EXCESS)
        assert all(i["rejected"]["filled"].shape == (1,) for i in infos)
        found = [i for i in infos if i["rejected"]["filled"][0]]
        assert len(found) > len(infos) // 2

    def test_no_eligible_proposal_reports_not_found(self):
        recorder = ProposalRecorder(max_excess_per_atom=1e-30)
        _, infos, _ = _run(recorder, n_iter=5)
        assert not any(i["rejected"]["filled"].any() for i in infos)
        assert all(int(i["rejected"]["n_eligible"]) == 0 for i in infos)


def _check_proposals(infos, moves, max_excess):
    selected = ProposalRecorder(max_excess_per_atom=1.0).selected(moves)
    backend = _backend()
    for i in infos:
        rej = i["rejected"]
        n_filled = int(rej["filled"].sum())
        # The filled slots come first, one per eligible proposal up to
        # the number of slots.
        assert n_filled == min(len(rej["filled"]), int(rej["n_eligible"]))
        assert rej["filled"][:n_filled].all()
        for s in range(n_filled):
            energy = backend(
                jnp.asarray(rej["positions"][s]),
                jnp.asarray(rej["types"][s]),
                jnp.asarray(rej["cell"][s]),
                0,
            ).energy
            # float32, summed in another order than inside the jitted step
            np.testing.assert_allclose(rej["energy"][s], energy, rtol=1e-4)
            assert rej["energy"][s] >= i["emax"]
            n_atoms = len(rej["types"][s])
            assert rej["energy"][s] - i["emax"] < max_excess * n_atoms
            assert selected[int(rej["move_idx"][s])]


class TestNsStepBatch:
    MAX_EXCESS = 1.5
    INTERVAL = 4

    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls):
        recorder = ProposalRecorder(
            max_excess_per_atom=cls.MAX_EXCESS, batch_interval=cls.INTERVAL
        )
        return _run(recorder, n_iter=20), _run(None, n_iter=20)

    def test_recording_does_not_change_the_sampling(self, runs):
        (res_on, infos_on, _), (res_off, infos_off, _) = runs
        np.testing.assert_allclose(
            [i["emax"] for i in infos_on],
            [i["emax"] for i in infos_off],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            res_on["positions"], res_off["positions"], atol=1e-5
        )

    def test_several_distinct_proposals_per_iteration(self, runs):
        (_, infos, moves), _ = runs
        _check_proposals(infos, moves, self.MAX_EXCESS)
        full = [i for i in infos if i["rejected"]["filled"].all()]
        assert full
        for i in full:
            pos = i["rejected"]["positions"].reshape(self.INTERVAL, -1)
            assert len(np.unique(pos, axis=0)) == self.INTERVAL


# ---------------------------------------------------------------------------
# Callback + writer
# ---------------------------------------------------------------------------


def _fake_info(n_runs, n_filled, n_slots=1, iteration_energy=1.0):
    """``n_filled[r]`` proposals for run ``r``, in ``n_slots`` slots."""
    pos, typ, cell = _bilayer()
    n = len(typ)
    filled = np.arange(n_slots)[None, :] < np.asarray(n_filled)[:, None]
    shape = (n_runs, n_slots)
    rej = {
        "filled": filled,
        "n_eligible": np.asarray(n_filled, np.int32) * 2,
        "positions": np.broadcast_to(pos, (*shape, n, 3)).copy(),
        "types": np.broadcast_to(typ, (*shape, n)).copy(),
        "cell": np.broadcast_to(cell, (*shape, 3, 3)).copy(),
        "energy": iteration_energy
        + 0.5
        + 0.1 * np.arange(n_slots)
        + np.zeros(shape),
        "move_idx": np.full(shape, 2, np.int32),
    }
    return {
        "emax": np.full(n_runs, iteration_energy),
        "rejected_proposals": rej,
        "_batcher": VmapRuns(n_runs=n_runs),
    }


class TestCallback:
    def _callback(
        self,
        tmp_path,
        n_runs,
        mode="w",
        restart=0,
        single_interval=1,
        batch_interval=None,
    ):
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
        return RejectedProposalCallback(
            writers,
            names,
            single_interval=single_interval,
            batch_interval=batch_interval,
        )

    def _read(self, tmp_path, r):
        return ase.io.read(tmp_path / f"ns.run{r:02d}.rejected.extxyz", ":")

    def test_writes_every_found_proposal(self, tmp_path):
        cb = self._callback(tmp_path, 2)
        for it in range(4):
            cb.on_iteration(it, None, _fake_info(2, [1, int(it != 2)]))
        cb.on_finish(None)

        assert [a.info["iter"] for a in self._read(tmp_path, 0)] == [
            0,
            1,
            2,
            3,
        ]
        assert [a.info["iter"] for a in self._read(tmp_path, 1)] == [0, 1, 3]
        a = self._read(tmp_path, 0)[0]
        assert a.info["move"] == "layer_slide_C"
        assert a.info["ns_energy"] == pytest.approx(1.5)
        assert a.info["emax"] == pytest.approx(1.0)
        assert a.info["excess"] == pytest.approx(0.5)
        assert a.info["excess_per_atom"] == pytest.approx(0.5 / len(a))
        assert a.info["n_eligible"] == 2
        assert a.info["single"] and not a.info["batch"]
        assert a.get_chemical_symbols().count("Li") == 3

    def test_batch_writes_the_proposals_of_every_interval_th_iteration(
        self, tmp_path
    ):
        cb = self._callback(
            tmp_path, 2, single_interval=None, batch_interval=3
        )
        for it in range(9):
            info = _fake_info(2, [3, 2 if it == 5 else 0], n_slots=3)
            cb.on_iteration(it, None, info)
        cb.on_finish(None)

        run0 = self._read(tmp_path, 0)
        assert [a.info["iter"] for a in run0] == [2, 2, 2, 5, 5, 5, 8, 8, 8]
        assert [a.info["ns_energy"] for a in run0[:3]] == pytest.approx(
            [1.5, 1.6, 1.7]
        )
        assert all(a.info["batch"] for a in run0)
        assert not any(a.info["single"] for a in run0)
        assert [a.info["iter"] for a in self._read(tmp_path, 1)] == [5, 5]

    def test_both_write_the_shared_proposal_once(self, tmp_path):
        cb = self._callback(tmp_path, 1, single_interval=2, batch_interval=3)
        for it in range(7):
            cb.on_iteration(it, None, _fake_info(1, [3], n_slots=3))
        cb.on_finish(None)

        frames = self._read(tmp_path, 0)
        rows = [
            (a.info["iter"], a.info["single"], a.info["batch"]) for a in frames
        ]
        assert rows == [
            (0, True, False),
            (2, True, True),
            (2, False, True),
            (2, False, True),
            (4, True, False),
            (5, False, True),
            (5, False, True),
            (5, False, True),
            (6, True, False),
        ]
        # The single proposal is the first draw.
        single = [a for a in frames if a.info["single"]]
        assert [a.info["ns_energy"] for a in single] == pytest.approx(
            [1.5] * 4
        )

    def test_single_follows_its_interval(self, tmp_path):
        cb = self._callback(tmp_path, 1, single_interval=3)
        for it in range(7):
            cb.on_iteration(it, None, _fake_info(1, [1]))
        frames = self._read(tmp_path, 0)
        assert [a.info["iter"] for a in frames] == [0, 3, 6]

    def test_single_run_info(self, tmp_path):
        cb = self._callback(
            tmp_path, 1, single_interval=None, batch_interval=2
        )
        info = _fake_info(1, [2], n_slots=2)
        info = {
            "emax": info["emax"][0],
            "rejected_proposals": jax.tree.map(
                lambda x: x[0], info["rejected_proposals"]
            ),
            "_batcher": SingleRun(),
        }
        cb.on_iteration(1, None, info)
        assert len(self._read(tmp_path, 0)) == 2

    def test_restart_drops_frames_past_the_checkpoint(self, tmp_path):
        cb = self._callback(tmp_path, 1)
        for it in range(5):
            cb.on_iteration(it, None, _fake_info(1, [1]))
        cb = self._callback(tmp_path, 1, mode="a", restart=3)
        cb.on_iteration(3, None, _fake_info(1, [1]))
        assert [a.info["iter"] for a in self._read(tmp_path, 0)] == [
            0,
            1,
            2,
            3,
        ]

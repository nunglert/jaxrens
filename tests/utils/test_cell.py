"""Tests for ``wrap_positions``, ``nonperiodic_safe_cell`` and the c-tilt
restriction in ``jaxrens.utils.cell``.

The graph backends (MACE, nequix) find neighbors with a finite set of periodic
images, which is complete only when atoms sit in the home cell. Atoms drift
out of it under unwrapped Cartesian moves, so ``wrap_positions`` has to put
them back without changing gradients, and leave non-periodic systems alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.backends._graph_neighbors import (
    _make_image_offsets,
    _neighbor_mask,
)
from jaxrens.utils.cell import (
    _ws_vertex_candidates,
    c_in_plane_reduced,
    check_cell_shape,
    get_volume,
    min_aspect_ratio,
    nonperiodic_safe_cell,
    worst_tilt_aspect,
    wrap_by_lattice_translations,
    wrap_positions,
)


def _ortho_cell(a=4.0, b=5.0, c=6.0):
    return jnp.diag(jnp.array([a, b, c], dtype=jnp.float32))


def _triclinic_cell():
    # Non-orthogonal but well-conditioned (rows are lattice vectors).
    return jnp.array(
        [[5.0, 0.0, 0.0], [1.2, 4.5, 0.0], [0.7, 0.9, 5.5]], dtype=jnp.float32
    )


class TestWrapPositions:
    """Check that positions wrap into the unit cell, that wrapping twice
    changes nothing, and that lattice translations don't matter."""

    def test_in_cell_positions_unchanged(self):
        cell = _ortho_cell()
        pos = jnp.array([[0.5, 0.5, 0.5], [1.0, 2.0, 3.0]], dtype=jnp.float32)
        out = wrap_positions(pos, cell)
        np.testing.assert_allclose(np.asarray(out), np.asarray(pos), atol=1e-5)

    def test_wraps_into_fractional_unit_box(self):
        cell = _triclinic_cell()
        rng = np.random.default_rng(0)
        frac = rng.uniform(-3.0, 4.0, size=(12, 3)).astype(np.float32)
        pos = jnp.asarray(frac) @ cell
        out = wrap_positions(pos, cell)
        out_frac = np.asarray(out) @ np.linalg.inv(np.asarray(cell))
        assert np.all(out_frac >= -1e-4)
        assert np.all(out_frac < 1.0 + 1e-4)

    def test_idempotent(self):
        cell = _triclinic_cell()
        rng = np.random.default_rng(1)
        pos = (
            jnp.asarray(rng.uniform(-2.0, 2.0, (8, 3)).astype(np.float32))
            @ cell
        )
        once = wrap_positions(pos, cell)
        twice = wrap_positions(once, cell)
        np.testing.assert_allclose(
            np.asarray(once), np.asarray(twice), atol=1e-5
        )

    def test_lattice_translation_invariance(self):
        """Shifting an atom by any integer combination of lattice vectors is
        a no-op after wrapping, the invariant the energy must respect."""
        cell = _triclinic_cell()
        rng = np.random.default_rng(2)
        pos = (
            jnp.asarray(rng.uniform(0.0, 1.0, (6, 3)).astype(np.float32))
            @ cell
        )
        n = np.array(
            [
                [2, -1, 3],
                [0, 0, 0],
                [-3, 4, -2],
                [1, 1, 1],
                [5, 0, -4],
                [0, -2, 1],
            ],
            dtype=np.float32,
        )
        shifted = pos + jnp.asarray(n) @ cell
        np.testing.assert_allclose(
            np.asarray(wrap_positions(pos, cell)),
            np.asarray(wrap_positions(shifted, cell)),
            atol=2e-4,
        )


class TestWrapByLatticeTranslations:
    """Check that the state wrap moves atoms only by whole lattice vectors,
    leaves in-cell atoms bit for bit, and ignores non-periodic cells."""

    def test_in_cell_positions_bit_for_bit(self):
        cell = _triclinic_cell()
        rng = np.random.default_rng(3)
        frac = rng.uniform(0.05, 0.95, (10, 3)).astype(np.float32)
        pos = jnp.asarray(frac) @ cell
        out = wrap_by_lattice_translations(pos, cell)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(pos))

    def test_moves_by_integer_lattice_vectors_into_home_cell(self):
        cell = _triclinic_cell()
        rng = np.random.default_rng(4)
        frac = rng.uniform(-300.0, 300.0, (12, 3)).astype(np.float32)
        pos = jnp.asarray(frac) @ cell
        out = wrap_by_lattice_translations(pos, cell)
        inv = np.linalg.inv(np.asarray(cell, dtype=np.float64))
        out_frac = np.asarray(out, dtype=np.float64) @ inv
        assert np.all(out_frac > -1e-3) and np.all(out_frac < 1.0 + 1e-3)
        diff = np.asarray(pos, np.float64) - np.asarray(out, np.float64)
        moved = diff @ inv
        np.testing.assert_allclose(moved, np.round(moved), atol=1e-2)

    def test_zero_cell_is_noop(self):
        cell = jnp.zeros((3, 3), dtype=jnp.float32)
        pos = jnp.array(
            [[-7.0, 3.0, 9.0], [12.0, -1.0, 0.5]], dtype=jnp.float32
        )
        out = wrap_by_lattice_translations(pos, cell)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(pos))

    def test_keeps_flat_sheet_flat_under_float32_cell_moves(self):
        """A flat sheet translated thousands of Angstrom away picks up
        out-of-plane noise from float32 cell transforms; wrapped back into
        the cell it stays flat to the float32 resolution of small numbers."""
        cell = jnp.array(
            [[7.4, 0.0, 0.0], [-3.7, 6.4, 0.0], [-1.0, 0.8, 15.5]],
            dtype=jnp.float32,
        )
        rng = np.random.default_rng(5)
        frac = np.column_stack(
            [rng.uniform(0, 1, 18), rng.uniform(0, 1, 18), np.full(18, 0.3)]
        ).astype(np.float32)
        sheet = jnp.asarray(frac) @ cell
        far = sheet + 300.0 * (cell[0] + cell[1])

        def out_of_plane_rms(pos, wrap):
            c = cell
            r = np.random.default_rng(6)
            for _ in range(300):
                if wrap:
                    pos = wrap_by_lattice_translations(pos, c)
                # Random small general deformation (tilts the sheet plane),
                # positions carried along by the float32 cell transform.
                t = np.eye(3, dtype=np.float32) + r.normal(
                    0, 0.01, (3, 3)
                ).astype(np.float32)
                new_c = c @ jnp.asarray(t)
                tr = jnp.linalg.inv(c) @ new_c
                pos = jnp.einsum(
                    "ij,jk->ik", pos, tr, precision=jax.lax.Precision.HIGHEST
                )
                c = new_c
            c64 = np.asarray(c, np.float64)
            n = np.cross(c64[0], c64[1])
            h = np.asarray(pos, np.float64) @ (n / np.linalg.norm(n))
            return np.std(h)

        rms_far = out_of_plane_rms(far, wrap=False)
        rms_wrapped = out_of_plane_rms(far, wrap=True)
        assert rms_wrapped < 2e-5
        assert rms_far > 10 * rms_wrapped


class TestNonPeriodic:
    """Check that a zero (non-periodic) cell leaves positions untouched and
    keeps the gradient free of NaNs."""

    def test_zero_cell_is_noop(self):
        cell = jnp.zeros((3, 3), dtype=jnp.float32)
        pos = jnp.array(
            [[-7.0, 3.0, 9.0], [12.0, -1.0, 0.5]], dtype=jnp.float32
        )
        out = wrap_positions(pos, cell)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(pos))

    def test_zero_cell_gradient_is_finite(self):
        cell = jnp.zeros((3, 3), dtype=jnp.float32)
        pos = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32)
        # inv of the zero cell is inf/NaN. The forward value hides it behind
        # ``where``, but without the safe-cell mask it leaks into the gradient.
        jac = jax.jacobian(lambda p: wrap_positions(p, cell))(pos)
        assert np.all(np.isfinite(np.asarray(jac)))


class TestGradient:
    """Check that wrapping leaves gradients unchanged, so forces pass
    through."""

    def test_jacobian_is_identity_within_cell(self):
        """``d(wrapped)/d(positions)`` is the identity almost everywhere:
        ``floor`` has zero gradient, so galilean/HMC forces are unchanged."""
        cell = _triclinic_cell()
        # Away from the cell faces, where floor is discontinuous.
        pos = jnp.array([[0.31, 0.42, 0.55]], dtype=jnp.float32) @ cell

        def wrap_one(p):
            return wrap_positions(p, cell)

        jac = jax.jacobian(wrap_one)(pos)  # shape (1, 3, 1, 3)
        jac = np.asarray(jac).reshape(3, 3)
        np.testing.assert_allclose(jac, np.eye(3), atol=1e-4)


class TestNeighborInvariance:
    """Check that wrapping fixes the bug where an atom that drifted by a
    lattice vector loses its edges in ``_neighbor_mask``, which only sees a
    finite set of periodic images."""

    def _setup(self):
        cell = _ortho_cell(4.0, 4.0, 4.0)
        # Two atoms that are real neighbors across a face (r ~ 1.0 < cutoff).
        pos = jnp.array([[0.5, 0.5, 0.5], [3.5, 0.5, 0.5]], dtype=jnp.float32)
        offsets = jnp.asarray(_make_image_offsets(2, 2, 2))  # 27 images
        r_cutoff = 1.5
        return cell, pos, offsets, r_cutoff

    def test_raw_mask_changes_when_atom_drifts(self):
        """Without wrapping, drifting an atom by a lattice vector changes the
        neighbor count, which shows the bug exists."""
        cell, pos, offsets, r_cutoff = self._setup()
        base = _neighbor_mask(pos, cell, r_cutoff, offsets).sum()
        # Push atom 1 three cells along x. The true neighbor relation is
        # unchanged, but its nearest image now sits outside the {-1,0,1}
        # offsets.
        drifted = pos.at[1].add(jnp.array([3 * 4.0, 0.0, 0.0]))
        drifted_count = _neighbor_mask(drifted, cell, r_cutoff, offsets).sum()
        assert int(base) != int(drifted_count)

    def test_wrapped_mask_invariant_to_drift(self):
        """With wrapping, the neighbor count doesn't depend on the drift."""
        cell, pos, offsets, r_cutoff = self._setup()
        base = _neighbor_mask(
            wrap_positions(pos, cell), cell, r_cutoff, offsets
        ).sum()
        drifted = pos.at[1].add(jnp.array([3 * 4.0, 0.0, 0.0]))
        wrapped_count = _neighbor_mask(
            wrap_positions(drifted, cell), cell, r_cutoff, offsets
        ).sum()
        assert int(base) == int(wrapped_count)
        # The bond exists: each atom sees the other.
        assert int(base) == 2


class TestNonperiodicSafeCell:
    """Check that only a degenerate cell is replaced by the dummy box.

    Regression: the backends used to test ``trace(cell) == 0``, which also
    matches the zero-diagonal fcc primitive cell and its diagonal
    supercells, so such crystals were silently evaluated as vacuum clusters.
    """

    def test_zero_cell_gets_dummy_box(self):
        out = nonperiodic_safe_cell(jnp.zeros((3, 3)))
        np.testing.assert_allclose(np.asarray(out), 1000.0 * np.eye(3))

    @pytest.mark.parametrize("n", [1, 3])
    def test_zero_diagonal_fcc_primitive_kept(self, n):
        a = 4.0
        cell = (
            n
            * 0.5
            * a
            * jnp.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        )
        assert float(jnp.trace(cell)) == 0.0
        np.testing.assert_array_equal(
            np.asarray(nonperiodic_safe_cell(cell)), np.asarray(cell)
        )

    def test_regular_cells_kept(self):
        for cell in (_ortho_cell(), _triclinic_cell()):
            np.testing.assert_array_equal(
                np.asarray(nonperiodic_safe_cell(cell)), np.asarray(cell)
            )


class TestRestrictCInPlane:
    """In-plane tilt of c restricted to the Wigner-Seitz cell of (a, b)."""

    A = 7.38

    def _hex(self, cz=6.7, cpar=(0.0, 0.0), sx=1.0):
        a = np.array([self.A * sx, 0.0, 0.0])
        b = np.array([self.A / 2 * sx, self.A * np.sqrt(3) / 2, 0.0])
        return jnp.asarray(np.array([a, b, [cpar[0], cpar[1], cz]]))

    def _domain_grid(self, cell, n=41):
        """Points of a dense grid inside the WS cell of (a, b)."""
        a, b = np.asarray(cell[0]), np.asarray(cell[1])
        pts = []
        for x in np.linspace(-1, 1, n):
            for y in np.linspace(-1, 1, n):
                p = x * a + y * b
                if all(
                    abs(p @ L) <= 0.5 * (L @ L) for L in (a, b, a + b, a - b)
                ):
                    pts.append(p)
        return np.array(pts)

    def test_reduced_cases(self):
        a = np.asarray(self._hex()[0])
        b = np.asarray(self._hex()[1])
        ab = (a + b) / 9  # (a1 + a2) / 3, AB registry
        assert bool(c_in_plane_reduced(self._hex()))
        assert bool(c_in_plane_reduced(self._hex(cpar=ab[:2])))
        assert bool(c_in_plane_reduced(self._hex(cpar=(2 * ab)[:2])))
        assert not bool(c_in_plane_reduced(self._hex(cpar=(ab + a)[:2])))
        # Just inside / outside a vertex of the hexagon, at |a| / sqrt(3).
        v = (a + b) / 3
        assert bool(c_in_plane_reduced(self._hex(cpar=(0.999 * v)[:2])))
        assert not bool(c_in_plane_reduced(self._hex(cpar=(1.01 * v)[:2])))

    def test_vertices_of_hexagonal_and_rectangular_lattices(self):
        pts, valid = _ws_vertex_candidates(self._hex())
        pts = np.asarray(pts)[np.asarray(valid)]
        r = np.linalg.norm(pts, axis=1)
        np.testing.assert_allclose(r, self.A / np.sqrt(3), rtol=1e-5)
        assert len(np.unique(np.round(pts, 4), axis=0)) == 6
        rect = jnp.asarray(np.diag([4.0, 6.0, 7.0]))
        pts, valid = _ws_vertex_candidates(rect)
        corners = np.unique(
            np.round(np.asarray(pts)[np.asarray(valid)], 4), axis=0
        )
        np.testing.assert_allclose(np.abs(corners[:, :2]), [[2.0, 3.0]] * 4)

    @pytest.mark.parametrize(
        "cz, sx", [(6.7, 1.0), (13.4, 1.0), (22.0, 1.0), (9.0, 0.7)]
    )
    def _boundary(self, cell, n_angles=1440):
        """Points on the boundary of the WS cell, ray by ray.

        Along direction d, the boundary is at the smallest
        ``(|L|^2 / 2) / (d . L)`` over the lattice vectors with d . L > 0.
        """
        a, b = np.asarray(cell[0]), np.asarray(cell[1])
        lat = [a, b, a + b, a - b, -a, -b, -a - b, b - a]
        pts = []
        for t in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
            d = np.array([np.cos(t), np.sin(t), 0.0])
            r = min(0.5 * (L @ L) / (d @ L) for L in lat if d @ L > 1e-12)
            pts.append(r * d)
        return np.array(pts)

    @pytest.mark.parametrize(
        "cz, sx", [(6.7, 1.0), (13.4, 1.0), (22.0, 1.0), (9.0, 0.7)]
    )
    def test_worst_tilt_matches_boundary_search(self, cz, sx):
        cell = self._hex(cz=cz, sx=sx)
        vol = get_volume(cell)
        brute = min(
            float(
                min_aspect_ratio(
                    cell.at[2].set(jnp.array([p[0], p[1], cz])), vol
                )
            )
            for p in self._boundary(cell)
        )
        assert float(worst_tilt_aspect(cell)) == pytest.approx(brute, abs=1e-4)

    def test_worst_tilt_ignores_current_tilt(self):
        cell = self._hex(cz=13.4)
        ref = float(worst_tilt_aspect(cell))
        for p in self._domain_grid(cell, n=9):
            tilted = cell.at[2].set(jnp.array([p[0], p[1], 13.4]))
            assert float(worst_tilt_aspect(tilted)) == pytest.approx(
                ref, rel=1e-5
            )

    @pytest.mark.parametrize("min_aspect", [0.5, 0.7, 0.75, 0.8, 0.9])
    @pytest.mark.parametrize("cz", [6.7, 10.05, 13.4, 14.8])
    def test_same_verdict_for_every_tilt(self, cz, min_aspect):
        cell = self._hex(cz=cz)
        verdicts = {
            bool(
                check_cell_shape(
                    cell.at[2].set(jnp.array([p[0], p[1], cz])),
                    39,
                    1e4,
                    0.1,
                    min_aspect,
                    restrict_c_in_plane=True,
                )
            )
            for p in self._domain_grid(cell, n=15)
        }
        assert len(verdicts) == 1

    def test_outside_domain_is_invalid(self):
        a = np.asarray(self._hex()[0])
        cell = self._hex(cpar=(a + 0.1)[:2])
        assert bool(check_cell_shape(cell, 39, 1e4, 0.1, 0.3))
        assert not bool(
            check_cell_shape(cell, 39, 1e4, 0.1, 0.3, restrict_c_in_plane=True)
        )

    def test_flag_off_is_unchanged(self):
        # 0.8 cuts the hexagon of a two-sheet cell: centre valid, worst
        # vertex not.
        straight = self._hex()
        vol = get_volume(straight)
        pts, valid = _ws_vertex_candidates(straight)
        verts = np.asarray(pts)[np.asarray(valid)]
        tilted = [
            straight.at[2].set(jnp.array([v[0], v[1], 6.7])) for v in verts
        ]
        worst = min(tilted, key=lambda c: float(min_aspect_ratio(c, vol)))
        assert bool(check_cell_shape(straight, 39, 1e4, 0.1, 0.8))
        assert not bool(check_cell_shape(worst, 39, 1e4, 0.1, 0.8))
        # With the restriction the whole shape is excluded.
        for c in (straight, worst):
            assert not bool(
                check_cell_shape(
                    c, 39, 1e4, 0.1, 0.8, restrict_c_in_plane=True
                )
            )

"""Tests for the slab geometry in :mod:`jaxrens.surface`."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from jaxrens.surface import (
    SurfaceLattice,
    build_surface_geometry,
    in_region,
    min_distance_to_fixed,
    uniform_in_region,
)

A = 1.0
CELL = np.diag([3 * A, 3 * A, 10.0])


def _slab(n_layers=2, z0=0.0):
    """Simple-cubic slab with 3x3 atoms per layer, spacing ``A``."""
    pts = [
        (i * A, j * A, z0 + k * A)
        for k in range(n_layers)
        for i in range(3)
        for j in range(3)
    ]
    pos = np.asarray(pts, dtype=np.float64)
    return pos, np.zeros(len(pos), np.int32), ("Ar",) * len(pos)


def _geom(**kw):
    pos, types, syms = _slab()
    kw.setdefault("region_height", 3.0)
    return build_surface_geometry(pos, types, syms, CELL, **kw)


def test_region_bounds_and_volume():
    g = _geom(region_offset=0.5)
    assert g.slab_bottom == pytest.approx(0.0)
    assert g.slab_top == pytest.approx(1.0)
    assert g.z_lo == pytest.approx(1.5)
    assert g.z_hi == pytest.approx(4.5)
    assert g.area == pytest.approx(9.0)
    assert g.region_volume == pytest.approx(27.0)
    assert g.log_prior_volume(4) == pytest.approx(4 * np.log(27.0))
    assert g.vacuum_gap == pytest.approx(10.0 - 4.5)
    assert np.allclose(g.normal, [0, 0, 1])


def test_slab_straddling_the_boundary_is_rejected():
    pos, types, syms = _slab(z0=-0.5)  # layers at -0.5 and 0.5 -> wraps
    with pytest.raises(ValueError, match="straddles"):
        build_surface_geometry(pos, types, syms, CELL, region_height=2.0)


def test_region_must_fit_below_the_slab_image():
    with pytest.raises(ValueError, match="periodic"):
        _geom(region_height=9.5)


def test_region_floor_below_slab_is_rejected():
    with pytest.raises(ValueError, match="below the bottom"):
        _geom(region_offset=-2.0)


def test_lattice_must_be_commensurate_and_in_plane():
    good = SurfaceLattice(
        a=np.array([A, 0, 0]),
        b=np.array([0, A, 0]),
        layer_spacing=A,
        registry_offset=(0.5, 0.5),
    )
    assert _geom(lattice=good).lattice is good
    bad = SurfaceLattice(
        a=np.array([0.7 * A, 0, 0]),
        b=np.array([0, A, 0]),
        layer_spacing=A,
        registry_offset=(0.5, 0.5),
    )
    with pytest.raises(ValueError, match="commensurate"):
        _geom(lattice=bad)
    tilted = SurfaceLattice(
        a=np.array([A, 0, 0.3]),
        b=np.array([0, A, 0]),
        layer_spacing=A,
        registry_offset=(0.5, 0.5),
    )
    with pytest.raises(ValueError, match="not in the surface plane"):
        _geom(lattice=tilted)


def test_fingerprint_tracks_slab_and_region():
    assert _geom().fingerprint() == _geom().fingerprint()
    assert _geom().fingerprint() != _geom(region_height=2.0).fingerprint()


def test_uniform_in_region_stays_in_region_and_covers_it():
    g = _geom()
    pos = uniform_in_region(
        jax.random.key(0), 4000, g.cell[0], g.cell[1], g.normal, g.z_lo, g.z_hi
    )
    assert bool(in_region(pos, g.normal, g.period, g.z_lo, g.z_hi).all())
    frac = np.asarray(pos) @ np.linalg.inv(CELL)
    assert frac[:, :2].min() >= 0 and frac[:, :2].max() < 1
    # Uniform in height: mean at the region centre within MC error.
    z = np.asarray(pos)[:, 2]
    assert z.mean() == pytest.approx(0.5 * (g.z_lo + g.z_hi), abs=0.05)


def test_in_region_folds_heights():
    g = _geom()
    # An atom pushed through the top of the cell reappears inside the slab.
    pos = np.array([[0.5, 0.5, 10.0 + 0.2]])
    assert not bool(in_region(pos, g.normal, g.period, g.z_lo, g.z_hi)[0])


def test_min_distance_to_fixed_uses_minimum_image():
    fixed = np.array([[0.0, 0.0, 0.0]])
    pos = np.array([[2.9, 0.0, 0.0]])  # 0.1 away through the x boundary
    d = float(min_distance_to_fixed(pos, fixed, CELL))
    assert d == pytest.approx(0.1, abs=1e-5)

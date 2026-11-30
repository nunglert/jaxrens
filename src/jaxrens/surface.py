"""Surface geometry for slab nested sampling (Yang et al. 2024 setup).

The simulation cell is split along the surface normal into three regions:

1. a **fixed slab** at the bottom of the cell, whose atoms never move and are
   not part of the walker state (they enter the energy through
   :class:`~jaxrens.backends.frozen.FrozenEnvironment`);
2. the **sampling region** ``z_lo <= z <= z_hi`` above the slab, where the
   mobile atoms live, start as an ideal gas and are held by a reflective
   wall (:mod:`jaxrens.constraints.region`);
3. a **vacuum gap** above ``z_hi`` that keeps the mobile atoms out of range of
   the periodic image of the slab's bottom.

Heights are Cartesian distances along the unit normal ``n = a x b / |a x b|``
of the cell's ``(a, b)`` plane, folded into ``[0, h)`` with ``h = c . n`` the
cell period along ``n``.  The cell is fixed for a surface run, so every
geometric quantity here is a build-time constant.

- SurfaceLattice: primitive surface lattice used by the lattice moves
- SurfaceGeometry: fixed atoms, region bounds and lattice, built once
- build_surface_geometry: validate a slab and derive the geometry
- atom_heights / in_region / uniform_in_region: JAX helpers on that geometry
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

SLAB_SPREAD_MAX = 0.5
"""Largest allowed slab thickness, as a fraction of the cell period ``h``.

A thicker spread almost always means the slab straddles the cell boundary
along the normal, which the height convention here cannot represent."""


@dataclass(frozen=True)
class SurfaceLattice:
    """Primitive surface lattice for the lattice-jump moves.

    Attributes:
        a: First in-plane primitive vector (Cartesian, Angstrom).
        b: Second in-plane primitive vector (Cartesian, Angstrom).
        layer_spacing: Distance between adsorption layers along the normal.
        registry_offset: In-plane shift between the sites of neighbouring
            layers, in units of ``(a, b)``; ``(0.5, 0.5)`` for fcc(100),
            ``(1/3, 1/3)`` for fcc(111).
    """

    a: np.ndarray
    b: np.ndarray
    layer_spacing: float
    registry_offset: tuple[float, float]


@dataclass(frozen=True)
class SurfaceGeometry:
    """Everything the sampler needs to know about the fixed slab.

    Attributes:
        fixed_positions: ``(F, 3)`` Cartesian positions of the slab atoms.
        fixed_types: ``(F,)`` type codes, in the run's type-code space.
        fixed_symbols: Element symbol of each slab atom.
        cell: ``(3, 3)`` cell matrix, rows are lattice vectors.
        normal: Unit normal of the ``(a, b)`` plane.
        period: Cell period ``h = c . n`` along the normal.
        slab_bottom: Lowest slab-atom height.
        slab_top: Highest slab-atom height.
        z_lo: Lower bound of the sampling region (height).
        z_hi: Upper bound of the sampling region (the reflective wall).
        area: Surface area ``|a x b|``.
        lattice: Surface lattice, or ``None`` when not configured.
        ghost_type: Type code of the ghost species, or ``None``.  Ghosts are
            mobile atoms that interact with nothing; they let a fixed-size
            walker hold a variable number of real adsorbates.
        e_ref: Energy of the bare slab; subtracted from every evaluation so
            reported energies are relative to it.
    """

    fixed_positions: np.ndarray
    fixed_types: np.ndarray
    fixed_symbols: tuple[str, ...]
    cell: np.ndarray
    normal: np.ndarray
    period: float
    slab_bottom: float
    slab_top: float
    z_lo: float
    z_hi: float
    area: float
    lattice: SurfaceLattice | None = None
    e_ref: float = 0.0
    ghost_type: int | None = None

    @property
    def n_fixed(self) -> int:
        return int(self.fixed_positions.shape[0])

    @property
    def region_volume(self) -> float:
        return self.area * (self.z_hi - self.z_lo)

    @property
    def vacuum_gap(self) -> float:
        """Distance from the wall to the periodic image of the slab bottom."""
        return self.period - self.z_hi + self.slab_bottom

    def log_prior_volume(self, n_mobile: int) -> float:
        """``log Gamma_0`` of an ideal gas of ``n_mobile`` atoms in the region.

        The hard-core exclusion volume is not subtracted.  The term only
        shifts ``log Z`` and cancels in heat capacities and ensemble averages;
        it matters for absolute free energies.
        """
        return float(n_mobile * np.log(self.region_volume))

    def fingerprint(self) -> str:
        """Short hash of the slab and region, for restart compatibility."""
        h = hashlib.sha256()
        h.update(
            np.round(self.fixed_positions, 4).astype(np.float64).tobytes()
        )
        h.update(np.asarray(self.fixed_types, np.int64).tobytes())
        h.update(np.round(self.cell, 4).astype(np.float64).tobytes())
        h.update(np.round([self.z_lo, self.z_hi], 4).tobytes())
        return h.hexdigest()[:16]

    def with_e_ref(self, e_ref: float) -> SurfaceGeometry:
        from dataclasses import replace

        return replace(self, e_ref=float(e_ref))

    def summary(self, n_mobile: int) -> dict:
        """JSON-serialisable description written next to the run output."""
        return {
            "n_fixed": self.n_fixed,
            "n_mobile": int(n_mobile),
            "fixed_composition": {
                sym: self.fixed_symbols.count(sym)
                for sym in dict.fromkeys(self.fixed_symbols)
            },
            "normal": self.normal.tolist(),
            "period": self.period,
            "slab_bottom": self.slab_bottom,
            "slab_top": self.slab_top,
            "z_lo": self.z_lo,
            "z_hi": self.z_hi,
            "area": self.area,
            "region_volume": self.region_volume,
            "log_prior_volume": self.log_prior_volume(n_mobile),
            "e_ref": self.e_ref,
            "ghost_type": self.ghost_type,
            "fingerprint": self.fingerprint(),
        }


def normal_and_period(cell: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit normal of the ``(a, b)`` plane and the period ``h = c . n``."""
    cell = np.asarray(cell, dtype=np.float64)
    n = np.cross(cell[0], cell[1])
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError(
            "cell vectors a and b are parallel; no surface plane."
        )
    n = n / norm
    h = float(np.dot(cell[2], n))
    if h <= 0.0:
        raise ValueError(
            "cell vector c must point to the same side of the (a, b) plane "
            f"as a x b (c . n = {h:.4f} <= 0)."
        )
    return n, h


def _check_lattice(lattice: SurfaceLattice, cell: np.ndarray, normal) -> None:
    """The cell's ``a`` and ``b`` must be integer combinations of the lattice.

    Otherwise a lattice jump would not map a site onto an equivalent site
    under the periodic boundary, and the move would be pointless rather than
    wrong.  Out-of-plane lattice vectors are a configuration error.
    """
    for name, v in (("a", lattice.a), ("b", lattice.b)):
        if abs(float(np.dot(v, normal))) > 1e-3 * max(np.linalg.norm(v), 1.0):
            raise ValueError(
                f"surface.lattice.{name} = {v.tolist()} is not in the surface "
                "plane of the cell."
            )
    basis = np.stack([lattice.a, lattice.b])  # (2, 3)
    coeffs, *_ = np.linalg.lstsq(basis.T, np.asarray(cell[:2]).T, rcond=None)
    if not np.allclose(coeffs, np.round(coeffs), atol=1e-3):
        raise ValueError(
            "The cell's a and b vectors are not integer combinations of "
            "surface.lattice.a and surface.lattice.b (coefficients "
            f"{np.round(coeffs.T, 4).tolist()}).  The supercell must be "
            "commensurate with the surface lattice."
        )


def build_surface_geometry(
    fixed_positions: np.ndarray,
    fixed_types: np.ndarray,
    fixed_symbols: tuple[str, ...],
    cell: np.ndarray,
    *,
    region_height: float,
    region_offset: float = 0.0,
    lattice: SurfaceLattice | None = None,
    ghost_type: int | None = None,
) -> SurfaceGeometry:
    """Validate a slab and derive the sampling region above it.

    Args:
        fixed_positions: ``(F, 3)`` slab positions (Angstrom).
        fixed_types: ``(F,)`` slab type codes.
        fixed_symbols: Element symbol per slab atom.
        cell: ``(3, 3)`` cell matrix.
        region_height: Height of the sampling region (Angstrom).
        region_offset: ``z_lo - slab_top``; 0 puts the region floor at the
            top slab layer.
        lattice: Optional surface lattice for the lattice moves.

    Raises:
        ValueError: If the slab is empty, straddles the cell boundary along
            the normal, or the region does not fit into the cell.
    """
    pos = np.asarray(fixed_positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] == 0:
        raise ValueError("surface slab must contain at least one atom.")
    cell = np.asarray(cell, dtype=np.float64)
    normal, period = normal_and_period(cell)

    z = np.mod(pos @ normal, period)
    bottom, top = float(z.min()), float(z.max())
    if top - bottom > SLAB_SPREAD_MAX * period:
        raise ValueError(
            f"The slab spans {top - bottom:.3f} A of a {period:.3f} A cell "
            "along the surface normal.  It probably straddles the cell "
            "boundary; translate it so it sits at the bottom of the cell."
        )

    z_lo = top + float(region_offset)
    z_hi = z_lo + float(region_height)
    if z_lo <= bottom:
        raise ValueError(
            f"surface.region_offset={region_offset} puts the region floor "
            f"({z_lo:.3f} A) below the bottom of the slab ({bottom:.3f} A)."
        )
    if z_hi >= period + bottom:
        raise ValueError(
            f"The sampling region ends at {z_hi:.3f} A, beyond the periodic "
            f"image of the slab bottom ({period + bottom:.3f} A).  Lower "
            "surface.region_height or enlarge the cell along c."
        )

    if lattice is not None:
        _check_lattice(lattice, cell, normal)

    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    return SurfaceGeometry(
        fixed_positions=pos.astype(np.float32),
        fixed_types=np.asarray(fixed_types, dtype=np.int32),
        fixed_symbols=tuple(fixed_symbols),
        cell=cell.astype(np.float32),
        normal=normal.astype(np.float32),
        period=period,
        slab_bottom=bottom,
        slab_top=top,
        z_lo=z_lo,
        z_hi=z_hi,
        area=area,
        lattice=lattice,
        ghost_type=ghost_type,
    )


# ---------------------------------------------------------------------------
# JAX helpers (geometry passed as plain constants so they trace cleanly)
# ---------------------------------------------------------------------------


def atom_heights(positions, normal, period):
    """Height of every atom along ``normal``, folded into ``[0, period)``."""
    positions = jnp.asarray(positions)
    return jnp.mod(positions @ jnp.asarray(normal, positions.dtype), period)


def in_region(positions, normal, period, z_lo, z_hi):
    """Per-atom bool: is the atom inside ``[z_lo, z_hi]``?"""
    z = atom_heights(positions, normal, period)
    return (z >= z_lo) & (z <= z_hi)


def uniform_in_region(key, n_atoms, a, b, normal, z_lo, z_hi):
    """Draw ``n_atoms`` positions uniformly over the sampling region.

    ``r = u a + v b + t n`` with ``u, v ~ U[0, 1)`` and ``t ~ U[z_lo, z_hi]``.
    ``a`` and ``b`` are orthogonal to ``n``, so ``r . n = t`` and the draw is
    uniform in volume over the region slab.
    """
    a = jnp.asarray(a, jnp.float32)
    b = jnp.asarray(b, jnp.float32)
    n = jnp.asarray(normal, jnp.float32)
    u = jax.random.uniform(key, (n_atoms, 3))
    t = z_lo + u[:, 2:3] * (z_hi - z_lo)
    return u[:, 0:1] * a + u[:, 1:2] * b + t * n


def min_distance_to_fixed(positions, fixed_positions, cell):
    """Smallest minimum-image distance between a mobile and a fixed atom."""
    positions = jnp.asarray(positions)
    fixed = jnp.asarray(fixed_positions, positions.dtype)
    cell = jnp.asarray(cell, positions.dtype)
    d = positions[:, None, :] - fixed[None, :, :]
    frac = d @ jnp.linalg.inv(cell)
    frac = frac - jnp.round(frac)
    r = jnp.linalg.norm(frac @ cell, axis=-1)
    return jnp.min(r)


def min_real_distance(positions, types, fixed_positions, cell, ghost_type):
    """Smallest distance between real atoms, mobile-mobile or mobile-fixed.

    Ghost atoms (``types == ghost_type``) are ignored; with ``ghost_type``
    ``None`` every mobile atom is real.  Minimum-image convention.
    """
    positions = jnp.asarray(positions)
    cell = jnp.asarray(cell, positions.dtype)
    inv = jnp.linalg.inv(cell)
    n = positions.shape[0]
    real = (
        jnp.ones(n, bool)
        if ghost_type is None
        else jnp.asarray(types) != ghost_type
    )

    def mic(d):
        frac = d @ inv
        return jnp.linalg.norm((frac - jnp.round(frac)) @ cell, axis=-1)

    mm = mic(positions[:, None, :] - positions[None, :, :])
    pair_ok = real[:, None] & real[None, :] & ~jnp.eye(n, dtype=bool)
    d_mm = jnp.min(jnp.where(pair_ok, mm, jnp.inf))
    fixed = jnp.asarray(fixed_positions, positions.dtype)
    mf = mic(positions[:, None, :] - fixed[None, :, :])
    d_mf = jnp.min(jnp.where(real[:, None], mf, jnp.inf))
    return jnp.minimum(d_mm, d_mf)

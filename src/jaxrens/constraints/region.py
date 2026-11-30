"""Sampling-region constraint: the reflective wall of a slab run.

Every mobile atom must stay inside ``z_lo <= z <= z_hi``, where ``z`` is its
height along the surface normal folded into ``[0, period)`` (see
:mod:`jaxrens.surface`).  The upper bound is the wall that keeps the mobile
atoms out of the vacuum gap.  The lower bound stops an atom from tunnelling
through the slab and re-entering the cell from the top of the vacuum.

The cell is fixed in a surface run, so the bounds are build-time constants
and the predicate depends on positions only.  It is applied to the walker
state, which holds only the mobile atoms; it must **not** see the fixed
environment, whose atoms lie below ``z_lo`` by construction.
"""

from __future__ import annotations

import jax.numpy as jnp

from jaxrens.constraints.base import ConstraintDescriptor
from jaxrens.surface import in_region


def build_region(normal, period: float, z_lo: float, z_hi: float) -> object:
    """Build the region predicate.

    Args:
        normal: Unit surface normal, shape ``(3,)``.
        period: Cell period along the normal.
        z_lo: Region floor (height, Angstrom).
        z_hi: Region ceiling, the reflective wall.

    Returns:
        ``is_valid(positions, types, cell) -> bool`` scalar predicate.
    """
    n = jnp.asarray(normal, jnp.float32)

    def is_valid(positions, types, cell):
        return jnp.all(in_region(positions, n, period, z_lo, z_hi))

    return is_valid


def region_descriptor(
    normal, period: float, z_lo: float, z_hi: float
) -> ConstraintDescriptor:
    """Wrap the region predicate in a :class:`ConstraintDescriptor`."""
    return ConstraintDescriptor(
        name="surface_region",
        depends_on=frozenset({"positions"}),
        build=build_region,
        build_kwargs={
            "normal": tuple(float(x) for x in normal),
            "period": float(period),
            "z_lo": float(z_lo),
            "z_hi": float(z_hi),
        },
        reject_reason=4,
    )

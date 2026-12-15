"""Maximum empty gap along the sheet normal of a layered cell.

Rejects configurations with a slab of empty space, normal to the sheets,
thicker than ``w_max``.  Meant for layered systems sampled with a short-range
potential of cutoff ``r_cut``: if no atom lies within a slab thicker than
``r_cut``, no pair of atoms interacts across it, so the model energy no
longer depends on its thickness and the sampler can open it at no cost,
whatever the reference energy does.  Capping the gap at the cutoff keeps the
chain where the model can describe the opening.

The gap is measured on the fractional heights of all atoms along the normal
of (a, b), ``s3 in [0, 1)`` (the circular variable of
:func:`jaxrens.sampling.moves.layered_moves.fractional_heights`).  Sorted on
the circle, consecutive heights bound the empty slabs, the last one closing
the circle across the cell boundary (``1 + s3_first - s3_last``); the widest,
times the cell height ``c . n``, is the empty gap.

* An empty gallery is one gap, between the closest atoms of its two sheets.
* A gallery with Li in it is split by the Li: with Li in its middle it
  counts as two half gaps, so an occupied gallery can be up to about
  ``2 w_max`` wide, as the model still sees across it through the Li.
* A gallery whose Li all sit on one sheet leaves the gap between that Li
  layer and the other sheet, which is what the model cannot see across.

The gap is a lower bound on the distance between atoms on its two sides
(the in-plane offset is ignored), so the cap is conservative: a cell with
gap <= ``w_max`` may still have no pair across within ``w_max``.
"""

from __future__ import annotations

import jax.numpy as jnp

from jaxrens.constraints.base import ConstraintDescriptor
from jaxrens.sampling.moves.layered_moves import (
    _normal_and_height,
    fractional_heights,
)


def max_empty_gap(positions: jnp.ndarray, cell: jnp.ndarray) -> jnp.ndarray:
    """Thickest empty slab along the sheet normal, in Angstrom.

    Args:
        positions: (N, 3) Cartesian positions, wrapped or not.
        cell: (3, 3) cell, rows a, b, c; the sheets are parallel to (a, b).

    Returns:
        Scalar thickness of the widest empty slab.
    """
    _, height = _normal_and_height(cell)
    s = jnp.sort(fractional_heights(positions, cell))
    gaps = jnp.diff(s, append=s[:1] + 1.0)
    return jnp.max(gaps) * height


def build_max_empty_gap(w_max: float) -> object:
    """Build the maximum-empty-gap predicate.

    Args:
        w_max: Largest allowed empty gap (Angstrom), usually the cutoff of
            the potential that drives the sampling.

    Returns:
        ``is_valid(positions, types, cell) -> bool`` scalar predicate.  Only
        ``positions`` and ``cell`` are read.
    """

    def is_valid(positions, types, cell):
        return max_empty_gap(positions, cell) <= w_max

    return is_valid


def max_empty_gap_descriptor(w_max: float) -> ConstraintDescriptor:
    """Wrap the maximum-empty-gap predicate as a gate constraint.

    It reads positions and cell, so the gate checks it after every move that
    changes one of them.  Rejections share bucket 4 with the other
    configuration constraints.
    """
    return ConstraintDescriptor(
        name="max_empty_gap",
        depends_on=frozenset({"positions", "cell"}),
        build=build_max_empty_gap,
        build_kwargs={"w_max": float(w_max)},
        reject_reason=4,
    )

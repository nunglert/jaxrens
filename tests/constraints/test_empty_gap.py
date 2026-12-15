"""Tests for the maximum-empty-gap constraint of layered cells."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxrens.cli.schema.constraints import MaxEmptyGapConstraintSpec
from jaxrens.constraints.base import make_move_gate
from jaxrens.constraints.empty_gap import (
    build_max_empty_gap,
    max_empty_gap,
    max_empty_gap_descriptor,
)

A = 7.386
HEX_AB = np.array([[A, 0.0, 0.0], [-A / 2, A * np.sqrt(3) / 2, 0.0]])


def stack(sheet_z, li_z, height, corrugation=0.0, tilt=(0.0, 0.0)):
    """Flat 3-atom sheets at ``sheet_z`` and one Li per entry of ``li_z``.

    ``tilt`` is the in-plane part of c; heights are along z.
    """
    cell = np.vstack([HEX_AB, [tilt[0], tilt[1], height]])
    pos = []
    for z in sheet_z:
        for k, frac in enumerate([(0.0, 0.0), (1 / 3, 1 / 3), (2 / 3, 2 / 3)]):
            dz = corrugation * (k - 1)
            pos.append(frac[0] * cell[0] + frac[1] * cell[1] + [0, 0, z + dz])
    for z in li_z:
        pos.append(0.5 * cell[0] + [0, 0, z])
    types = jnp.zeros((len(pos),), dtype=jnp.int32)
    return jnp.asarray(pos), types, jnp.asarray(cell)


def gap(pos, cell):
    return float(max_empty_gap(pos, cell))


def test_empty_gallery_inside_the_cell():
    # Sheets at 0, 3.4, 8.4 in a 12 A cell, Li in the first gallery:
    # slabs 1.7, 1.7, 5.0 and 3.6.
    pos, _, cell = stack([0.0, 3.4, 8.4], [1.7], 12.0)
    assert gap(pos, cell) == pytest.approx(5.0, abs=1e-5)


def test_gap_across_the_cell_boundary():
    # Slabs 3.4 and 3.6 inside, 6.0 across the boundary (13 - 7.0).
    pos, _, cell = stack([0.0, 3.4, 7.0], [], 13.0)
    assert gap(pos, cell) == pytest.approx(6.0, abs=1e-5)


def test_li_in_the_middle_halves_a_gallery():
    # A 7 A gallery with Li at its centre is two 3.5 A slabs.
    pos, _, cell = stack([0.0, 7.0], [3.5], 10.4)
    assert gap(pos, cell) == pytest.approx(3.5, abs=1e-5)


def test_li_on_one_sheet_leaves_the_rest_of_the_gallery():
    # Li 1.8 A above the lower sheet of a 7 A gallery: 5.2 A left above it.
    pos, _, cell = stack([0.0, 7.0], [1.8], 10.4)
    assert gap(pos, cell) == pytest.approx(5.2, abs=1e-5)


def test_unwrapped_positions_and_tilted_c():
    pos, _, cell = stack([0.0, 3.4, 8.4], [1.7], 12.0, tilt=(1.2, -0.7))
    shifted = pos + 2.0 * cell[2] - cell[0]
    assert gap(shifted, cell) == pytest.approx(5.0, abs=1e-5)


def test_corrugated_sheets_measure_closest_atoms():
    # Corrugation 0.1 A: each sheet spans [z - 0.1, z + 0.1], so the 5.0 A
    # gallery between mean planes is 4.8 A between closest atoms.
    pos, _, cell = stack([0.0, 3.4, 8.4], [], 12.0, corrugation=0.1)
    assert gap(pos, cell) == pytest.approx(4.8, abs=1e-5)


@pytest.mark.parametrize("w_max, ok", [(5.1, True), (5.0, True), (4.9, False)])
def test_predicate(w_max, ok):
    pos, types, cell = stack([0.0, 3.4, 8.4], [1.7], 12.0)
    assert bool(build_max_empty_gap(w_max)(pos, types, cell)) is ok


def test_predicate_is_jit_and_vmap_safe():
    pred = build_max_empty_gap(5.5)
    states = [
        stack([0.0, 3.4, 3.4 + w], [1.7], 3.4 + w + 3.6) for w in (5.0, 6.0)
    ]
    pos = jnp.stack([s[0] for s in states])
    types = jnp.stack([s[1] for s in states])
    cells = jnp.stack([s[2] for s in states])
    ok = jax.jit(jax.vmap(pred))(pos, types, cells)
    assert np.asarray(ok).tolist() == [True, False]


def test_gate_pairs_with_position_and_cell_moves_only():
    desc = max_empty_gap_descriptor(5.0)
    assert make_move_gate((desc,), frozenset({"positions"})) is not None
    assert make_move_gate((desc,), frozenset({"cell"})) is not None
    assert make_move_gate((desc,), frozenset({"types"})) is None
    pos, types, cell = stack([0.0, 3.4, 9.4], [], 12.0)  # widest 6.0
    ok, reason = make_move_gate((desc,), frozenset({"cell"}))(pos, types, cell)
    assert not bool(ok) and int(reason) == 4


def test_spec_builds_the_descriptor():
    desc = MaxEmptyGapConstraintSpec(w_max=6.0).to_descriptor(
        symbol_map={0: "C"}
    )
    assert desc.name == "max_empty_gap"
    assert desc.build_kwargs == {"w_max": 6.0}


def test_spec_rejects_non_positive_width():
    with pytest.raises(ValueError):
        MaxEmptyGapConstraintSpec(w_max=0.0)

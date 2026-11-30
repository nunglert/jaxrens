"""Pydantic schema for the ``surface`` section: slab nested sampling.

Follows the three-region setup of Yang, Partay and Wexler (PCCP 26, 13862,
2024), also used by Riccius et al. (2026) for Cu(100) oxidation:

1. a fixed slab, read from ``slab_file``;
2. a sampling region of height ``region_height`` above it, where the mobile
   atoms start as an ideal gas and are held by a reflective wall;
3. the rest of the cell along ``c``, left as vacuum.

The mobile atoms come from ``init.start_species`` (or a restart file).  The
slab's atoms are never part of the walker state.

Example YAML::

    surface:
      slab_file: cu100_c4x4_slab.extxyz
      region_height: 15.0
      lattice:                          # only needed for lattice moves
        a: [2.556, 0.0, 0.0]
        b: [0.0, 2.556, 0.0]
        layer_spacing: 1.807
        registry_offset: [0.5, 0.5]
    init:
      start_species: "29 24, 8 16"
    moves:
      - {type: gmc, weight: 7.5, n_reflect: 10}
      - {type: reinsert, weight: 1}
      - {type: species_swap, weight: 1}
      - {type: lattice_site, weight: 2}
      - {type: layer_hop, weight: 2}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from jaxrens.surface import SurfaceLattice


class SurfaceLatticeSpec(BaseModel):
    """Primitive surface lattice, used only by the lattice-jump moves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    a: tuple[float, float, float] = Field(
        description=(
            "First primitive in-plane lattice vector (Cartesian, Angstrom).  "
            "The cell's a and b vectors must be integer combinations of "
            "``a`` and ``b``."
        ),
    )
    b: tuple[float, float, float] = Field(
        description="Second primitive in-plane lattice vector (Angstrom).",
    )
    layer_spacing: float = Field(
        gt=0.0,
        description=(
            "Distance between adjacent layers along the surface normal "
            "(Angstrom).  Used by ``layer_hop``."
        ),
    )
    registry_offset: tuple[float, float] = Field(
        default=(0.5, 0.5),
        description=(
            "In-plane shift between the sites of adjacent layers, in units "
            "of ``(a, b)``.  ``[0.5, 0.5]`` for fcc(100) and bcc(110)-like "
            "stacking, ``[1/3, 1/3]`` for fcc(111)."
        ),
    )

    def to_lattice(self) -> SurfaceLattice:
        return SurfaceLattice(
            a=np.asarray(self.a, dtype=np.float64),
            b=np.asarray(self.b, dtype=np.float64),
            layer_spacing=float(self.layer_spacing),
            registry_offset=tuple(float(x) for x in self.registry_offset),
        )


class SurfaceSpec(BaseModel):
    """Fixed slab plus a sampling region for the mobile atoms above it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slab_file: Path = Field(
        description=(
            "Single-frame structure file holding the fixed slab and the "
            "simulation cell.  Every atom in it is fixed.  The slab must sit "
            "at the bottom of the cell along the normal of the (a, b) plane, "
            "and the cell must leave room above it for the sampling region "
            "and a vacuum gap."
        ),
    )
    region_height: float = Field(
        gt=0.0,
        description=(
            "Height of the sampling region above the slab (Angstrom).  The "
            "reflective wall sits at its top.  Yang et al. use the potential "
            "cutoff; Riccius et al. use 15 A.  Keeping it near the cutoff "
            "avoids atoms drifting where they interact with nothing."
        ),
    )
    region_offset: float = Field(
        default=0.0,
        description=(
            "Region floor relative to the topmost slab atom (Angstrom).  "
            "0 places the floor at the top slab layer; mobile atoms below it "
            "are rejected."
        ),
    )
    lattice: SurfaceLatticeSpec | None = Field(
        default=None,
        description=(
            "Primitive surface lattice.  Required by the ``lattice_site`` "
            "and ``layer_hop`` moves, ignored otherwise."
        ),
    )
    ghost_species: str | None = Field(
        default=None,
        description=(
            "Element symbol of a *ghost* species: mobile atoms that interact "
            "with nothing, so a walker of fixed size can hold a variable "
            "number of real adsorbates.  Typically ``X`` (atomic number 0 "
            "in ``init.start_species``).  Converting real atoms to ghosts "
            "(``alchemical_morph``, ``semi_grand`` or ``xrens`` exchange) "
            "then changes the coverage.  The resolver checks that the "
            "backend really ignores them (for ``lj``: epsilon 0 for that "
            "species); ghosts get no distance floors and are left out of "
            "trajectory frames."
        ),
    )

"""Build the fixed LJ(111) slab of Yang, Partay & Wexler (PCCP 26, 13862, 2024).

Reduced LJ units (sigma = epsilon = 1).  Setup from Sec. 2.2.2 of the paper:

- fcc LJ solid with nearest-neighbour distance 2^(1/6) sigma, so the (111)
  interlayer spacing is 0.9165 sigma (the paper quotes 0.92 sigma);
- 4 x 4 surface cell (16 atoms per monolayer), five fixed layers, i.e. a
  slab about 3.7 sigma (~4 sigma) thick;
- above it a 4 sigma sampling region (region 2) and a vacuum gap of at least
  the 4 sigma cutoff (region 3), so mobile atoms never see the slab bottom.

Writes ``slab.extxyz`` next to this script and prints the numbers that go
into ``surface.lattice`` in the configs.

Usage::

    python make_slab.py [--layers 5] [--size 4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.build import fcc111

NN = 2 ** (1 / 6)  # nearest-neighbour distance, sigma
A_FCC = NN * np.sqrt(2)  # cubic lattice constant
D111 = A_FCC / np.sqrt(3)  # (111) interlayer spacing
CUTOFF = 4.0
REGION = 4.0


def build(layers: int = 5, size: int = 4):
    slab = fcc111(
        "Ar", size=(size, size, layers), a=A_FCC, vacuum=0.0, periodic=True
    )
    pos = slab.get_positions()
    pos[:, 2] -= pos[:, 2].min()
    slab.set_positions(pos)
    top = pos[:, 2].max()
    cell = slab.get_cell().array.copy()
    # region (REGION) + vacuum gap of at least CUTOFF, plus a small margin
    cell[2] = [0.0, 0.0, top + REGION + CUTOFF + 0.25]
    slab.set_cell(cell)
    slab.info.clear()
    return slab


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument(
        "--out", default=str(Path(__file__).with_name("slab.extxyz"))
    )
    args = ap.parse_args()

    slab = build(args.layers, args.size)
    slab.write(args.out)
    cell = slab.get_cell().array
    a_s = cell[0] / args.size
    b_s = cell[1] / args.size
    print(f"wrote {args.out}: {len(slab)} atoms, cell\n{np.round(cell, 6)}")
    print("surface.lattice:")
    print(f"  a: [{a_s[0]:.6f}, {a_s[1]:.6f}, 0.0]")
    print(f"  b: [{b_s[0]:.6f}, {b_s[1]:.6f}, 0.0]")
    print(f"  layer_spacing: {D111:.6f}")
    print("  registry_offset: [0.333333, 0.333333]")


if __name__ == "__main__":
    main()

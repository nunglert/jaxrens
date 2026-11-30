# 6. LJ adsorbates on a surface

Four Lennard-Jones particles on a fixed LJ(111) slab: the system Yang,
Pártay and Wexler used to introduce slab nested sampling. The result is the
heat capacity of the adsorbate layer. Its peaks mark condensation from the
gas onto the surface and, at lower temperature, ordering inside the
adlayer. {doc}`../user/applications/surfaces` explains what jaxrens does
underneath.

This is a reduced version of the paper's setup, with 40 instead of 80
walkers per free particle. It takes about half an hour on a CPU and
correspondingly less on a GPU, so this page mostly reads the config. All
commands run from `examples/tutorials/05_lj_surface/`.

## 1. Build the slab

The fixed atoms and the cell come from a structure file. `make_slab.py`
builds Yang's slab: an fcc LJ solid with nearest-neighbour distance
$2^{1/6}\sigma$, a 4×4 (111) surface cell with 16 atoms per layer, and five
layers. Above it the cell leaves room for a 4 σ sampling region and a
vacuum gap of at least the 4 σ cutoff.

```bash
python make_slab.py
```

```text
wrote .../slab.extxyz: 80 atoms, cell
[[ 4.489848  0.        0.      ]
 [ 2.244924  3.888323  0.      ]
 [ 0.        0.       11.915946]]
surface.lattice:
  a: [1.122462, 0.000000, 0.0]
  b: [0.561231, 0.972081, 0.0]
  layer_spacing: 0.916486
  registry_offset: [0.333333, 0.333333]
```

The printed lattice goes into the config. It is only needed by the
`lattice_site` and `layer_hop` moves.

## 2. The config

`examples/tutorials/05_lj_surface/config.yaml`:

```{literalinclude} ../../examples/tutorials/05_lj_surface/config.yaml
:language: yaml
```

## Why these parameters

**`surface:`** is what makes this a slab run. The walkers hold only the 4
particles from `init.start_species`. The 80 slab atoms enter every energy
evaluation but never move, and energies are reported relative to the bare
slab. `region_height: 4.0` equals the cutoff, as in the paper. A particle
anywhere in the region feels the surface, so there are no flat-energy
regions where the sampler loses track.

**`termination: iteration`** replaces the default prior-mass criterion. That
criterion judges the evidence at $\beta = 1$, i.e. $kT = \varepsilon$ in
reduced units. Here it would stop the run around iteration 1 900, above the
ordering transition this tutorial is after.

**`backend.shift: true`** shifts the LJ potential to zero at the 4 σ cutoff,
as in the paper. **`supercell_trafo: [2, 2, 1]`** adds the in-plane periodic
images. The (111) cell is only 3.9 σ wide perpendicular to its edges, less
than the cutoff, but images at ±1 cell cover it. Larger image sets give the
same slab energy. Along $c$ the cell is longer than twice the cutoff, so no
images are needed.

**`constraints: minimum_distance 0.7`** is a hard core at 0.7 σ, where the
LJ energy is already about 250 ε. It excludes nothing thermally relevant,
but keeps the first random walkers free of overlaps whose energies are huge
enough to cause numerical trouble. In a slab run the floor also applies
between particles and slab atoms. The initial walkers are drawn under it,
which is why `random_init_max_n_tries` is raised.

**`moves:`** GMC and `single_atom` do the local exploration, and GMC
reflects off the wall of the region. `reinsert` brings stray particles back
from the gas. `lattice_site` hops a particle to an equivalent site, and
`layer_hop` moves it to the layer above or below. The jump moves have no
step size to adapt, so adaptation skips them.

## 3. Run it

```bash
jaxrens validate -c config.yaml --full
jaxrens run -c config.yaml
```

Besides the usual outputs, `output/lj111.surface.json` records the region,
the bare-slab energy `e_ref` and `log_prior_volume`, which absolute free
energies need. The trajectory frames contain all 84 atoms, slab first.

## 4. Heat capacity

```bash
jaxrens analyze output/lj111.final.checkpoint.h5 \
    --t-min 0.05 --t-max 2.0 --n-t 200 --k-b 1
```

`--k-b 1` makes the temperature axis $kT/\varepsilon$. Expect a broad
condensation peak around $kT \approx 0.8$–$0.9\,\varepsilon$, in the range
of 0.7–1.0 that Yang et al. report, and the ordering transition at
$kT \approx 0.2$–$0.5\,\varepsilon$. The paper plots the heat capacity per
free particle including the kinetic $\tfrac32 k_\text{B}$. Divide by 4 and
add 1.5 to compare.

## Going further

- **Coverage.** Change `start_species` to `"18 N"` for $N/16$ ML and scale
  `n_live` with $N$. Repeating this over $N = 1 \dots 16$ and joining the
  heat-capacity peaks gives the coverage–temperature phase diagram of
  Fig. 4b in the paper.
- **Paper scale.** Use `n_live: 80 * N` and `250 * n_live` iterations, which
  gives 640 walkers and 160 000 iterations at 8/16 ML. That is a GPU job.
- **Other facets.** For fcc(100) use `fcc100` in `make_slab.py` and
  `registry_offset: [0.5, 0.5]`.
- **Real materials.** Swap the backend for a machine-learned potential and
  add per-pair `minimum_distance` floors, as Riccius et al. did for Cu–O on
  Cu(100).

# Slab nested sampling

A `surface:` section turns a run into nested sampling of mobile atoms on a
fixed slab. Use it for adsorbate phase diagrams, overlayers and surface
reconstructions. The setup follows Yang, Pártay and Wexler [^yang], which
Riccius et al. [^riccius] used with a machine-learned potential for the
oxidation of Cu(100).

This page explains the model, what jaxrens does with it, and what to watch
out for. Every key is listed in the {doc}`../../reference/config`
(``surface:`` section), and {doc}`../../tutorials/05_lj_surface` runs a
complete example.

## The model

The periodic cell is split along the normal $\hat n$ of its $(a, b)$ plane
into three regions:

```{image} /_static/figures/surface_cell.svg
:alt: Side view of a slab-run cell: fixed slab, sampling region with mobile atoms below a reflective wall, and a vacuum gap of at least one cutoff up to the periodic image of the slab.
:width: 560px
:align: center
```

- **Region 1, the fixed slab**, is read from `surface.slab_file`. That file
  also defines the cell, which stays fixed for the whole run. The slab must
  sit at the bottom of the cell along $\hat n$.
- **Region 2, the sampling region**, starts at the top slab layer
  ($z_\text{lo}$, shifted by `region_offset`) and is `region_height` high.
  The mobile atoms (from `init.start_species`) live here. Every walker starts
  with them placed uniformly at random, i.e. as an ideal gas.
- **Region 3, the vacuum**, is the rest of the cell. The wall at
  $z_\text{hi}$ keeps mobile atoms out of it, so they never interact with the
  periodic image of the bottom of the slab. jaxrens warns when this gap is
  thinner than the backend cutoff.

Heights are $z = (\mathbf r \cdot \hat n) \bmod h$, where $h = \mathbf c \cdot
\hat n$ is the cell period along the normal, so the cell may be triclinic.

The partition function is the canonical one of the mobile atoms in the
field of the slab,

$$
Z(\beta) = \int_{\text{region}^N} e^{-\beta\,[E(\text{slab} + \mathbf x) -
E_\text{ref}]}\,\mathrm d\mathbf x ,
$$

and nested sampling estimates it from the uniform prior over region 2. The
phase-space volume of that prior is

$$
\Gamma_0 = V_\text{region}^{N}, \qquad V_\text{region} = A\,(z_\text{hi} -
z_\text{lo}),
$$

with $A = |\mathbf a \times \mathbf b|$ the surface area.

## How jaxrens implements it

### Walkers hold only the mobile atoms

The fixed atoms are not part of the walker state. The resolver splits them
off and wraps the energy backend in a `FrozenEnvironment`, which re-attaches
them on every evaluation:

$$
E(\mathbf x) = E_\text{backend}(\text{slab} + \mathbf x) - E_\text{ref},
$$

where $E_\text{ref}$ is the energy of the bare slab. Forces are the mobile
rows of the full forces. Because the slab is not in the state, no move can
displace it: this holds by construction for every move, including ones
written later.

Energies are reported **relative to the bare slab**. The shift is a
constant, so it changes nothing in the sampling. Without it, per-atom
settings such as `init.start_energy_ceiling_per_atom` would be swamped by the
slab energy, because they are scaled by the number of mobile atoms.
$E_\text{ref}$ is written to `<prefix>.surface.json` (see {ref}`surface-output`),
so absolute energies can be recovered.

The wrapper sits inside the Hamiltonian, below the ensemble term and above
the soft core. The soft-core repulsion therefore also acts between mobile
and fixed atoms.

### The wall is a constraint

The sampling region is added automatically as a configuration constraint
(`surface_region`). Every move that changes positions is rejected if it
leaves any mobile atom outside $[z_\text{lo}, z_\text{hi}]$, exactly like a
proposal above the energy ceiling. The lower bound matters too: an atom that
tunnelled through the slab would otherwise re-enter the cell from the top of
the vacuum.

Pairwise constraints see the slab. A `minimum_distance` floor applies to
mobile–mobile **and** mobile–fixed pairs, so it protects a machine-learned
potential from unphysical contacts with the surface as well. This is how
Riccius et al. used their hard-sphere floors.

GMC trajectories reflect off the wall. Without help, a trajectory that
crosses the wall carries on through the vacuum and the whole move is then
rejected by the constraint. In a slab run, a GMC step that leaves an atom
outside the region instead flips the normal component of that atom's
direction. The reflection depends only on the position and is its own
inverse, so the uniform target stays invariant. On the LJ test system it
raised the GMC acceptance from about 0.3 to about 0.5.

### Initial walkers

Each walker's mobile atoms are drawn uniformly over region 2. The whole
configuration is redrawn until it passes the energy ceiling,
`init.init_distance_criterion` (between mobile atoms, and between mobile and
fixed atoms) and every configured constraint. Redrawing whole walkers keeps
the initial population exactly uniform over the allowed region; placing
atoms one at a time would not.

With tight distance floors and many atoms most draws fail. For example, for
24 Cu + 16 O with Riccius' floors, only about 1 % of draws pass. Raise
`init.random_init_max_n_tries` accordingly. `init.pos_randomization_mode`
and `init.random_initialise_cell` do not apply to slab runs.

### Moves

Any atom move works unchanged: `gmc`, `single_atom`, `random_walk`, `hmc`,
and `species_swap` for several mobile species. GMC alone, however, does not
decorrelate adsorbates well. An adatom in a hollow site is separated from
the equivalent neighbouring sites by a barrier, so walkers stay in the site
pattern they were cloned from. Riccius et al. showed this for a single
adatom on Cu(100), which GMC alone spread unevenly over the eight equivalent
hollow sites. Three single-atom jump moves connect such regions in one step:

```{image} /_static/figures/surface_moves.svg
:alt: The three surface moves in side view: reinsert moves a stranded gas atom to a random point of the region, lattice_site hops an adatom by lattice vectors to an equivalent site, layer_hop moves an atom on top of the adlayer down into a vacancy.
:width: 100%
:align: center
```

The dashed circle is the moved atom's old position.

| Move | Proposal | Fixes |
|---|---|---|
| `reinsert` | one atom to a uniformly random point of region 2 | atoms stranded in the gas phase or in a poor site |
| `lattice_site` | one atom by $i\,\mathbf a_s + j\,\mathbf b_s$, $(i,j) \ne 0$ | adsorbates stuck on one set of equivalent sites |
| `layer_hop` | one atom by $\pm(\mathbf o + d\,\hat n) + i\,\mathbf a_s + j\,\mathbf b_s$ | adatom–vacancy pairs, layer occupancy |

Here $\mathbf a_s, \mathbf b_s$ are the primitive surface lattice vectors,
$d$ the layer spacing and $\mathbf o$ the in-plane registry offset between
adjacent layers. All three come from `surface.lattice`, which `lattice_site`
and `layer_hop` require. The registry offset is $(\tfrac12, \tfrac12)$ on
fcc(100) and $(\tfrac13, \tfrac13)$ on fcc(111). The cell's $\mathbf a$ and
$\mathbf b$ must be integer combinations of $\mathbf a_s, \mathbf b_s$; the
resolver checks this.

Each jump set is closed under negation and drawn uniformly, and the atom is
picked uniformly. The proposals are therefore symmetric, and the plain
$E < E_\text{max}$ test (plus the constraints) is a valid nested-sampling
acceptance. `species:` restricts any of them to some elements, e.g. to move
only O.

These moves have no continuous step size. Step-size adaptation leaves them
alone, and their `step_size` and `target_acceptance` keys do nothing. The
same holds for `species_swap`.

A reasonable mix, following Riccius et al.:

```yaml
moves:
  - {type: gmc, weight: 7.5, n_reflect: 10}
  - {type: reinsert, weight: 1}
  - {type: species_swap, weight: 1}       # only with several mobile species
  - {type: lattice_site, weight: 2}
  - {type: layer_hop, weight: 2}
```

### What a slab run rules out

The cell is fixed, so the following are rejected at parse time: the
`volume`, `shear` and `stretch` cell moves, the layered-material moves, the
NPT ensemble, a nonzero pressure in a semi-grand ensemble, and pressure
replica exchange. The mobile atoms must come from `init.start_species`, or
from `init.restart_file` to resume.

## Composition, coverage and replica exchange

The number of *mobile slots* in a walker is fixed, but what fills them need
not be. Two ingredients make the composition, and with ghosts the coverage,
a variable:

- **`alchemical_morph`** changes one mobile atom's species. Give it a
  `species:` scope so it only morphs among the mobile species and never
  turns an adsorbate into the slab's element. It has no step size and is
  not adapted.
- **Ghosts** (`surface.ghost_species`) are mobile atoms that interact with
  nothing. A slot holding a ghost is empty, so morphing between an
  adsorbate and the ghost is adsorption and desorption at fixed array size.

### Ghosts

Use `X` (atomic number 0) as the ghost: `init.start_species: "0 12, 8 4"`
gives 16 slots, 4 of them O. The backend must ignore the ghost species. For
`lj`, give it epsilon 0 in a per-species list; geometric mixing then
switches off every pair involving it:

```yaml
backend: {type: lj, epsilon: [0.0, 1.0], sigma: [1.0, 1.0], cutoff: 4.0, ...}
surface: {slab_file: slab.extxyz, region_height: 4.0, ghost_species: X}
```

jaxrens checks this before sampling. It places ghosts on a slab atom, on top
of each other and next to a real atom, and refuses to run if any energy
changes. Ghosts are an ideal gas in the region, so they get no distance
floors (a floor would change the weight of each coverage by an excluded
volume), they are left out of the initial distance check, and trajectory
frames drop them. Backends with a z-table (MACE and other models) cannot
represent `X` yet.

### Type-code columns

Chemical potentials and target compositions are vectors with **one column
per type code**, and in a slab run the slab's elements count too. With LJ
the codes follow the sorted atomic numbers: for `X` ghosts and O on a Cu
slab they are `0=X, 1=O, 2=Cu`. The resolver checks the widths and logs the
column order.

### Semi-grand: a chemical-potential ladder

`ensemble: semi_grand` with one μ vector samples a fluctuating composition
at fixed μ. A list of μ vectors under `inter_re: {flavor: semi_grand}`
runs one replica per μ and exchanges walkers between them. Exchanges cost
no energy evaluations: only the −μ·N term changes, and it counts mobile
atoms only.

```yaml
inter_re:
  flavor: semi_grand
  chemical_potentials:          # columns: X, Ar
    - [0.0, -10.0]
    - [0.0,  -3.0]
    - [0.0,   2.0]
moves:
  - {type: gmc, weight: 4}
  - {type: alchemical_morph, species: [Ar, X], weight: 1}
```

With ghosts this is adsorption at fixed μ_Ar − μ_X. In a three-replica LJ
test (3 Ar + 3 ghost slots on a 3×3 Ar(100) slab) the ladder above settled
at 0, 5 and 6 adsorbed atoms. A semi-grand walker with $M$ slots and $n$
real atoms carries the weight $\binom{M}{n} e^{\beta\Delta\mu\, n}
V^{M-n}\,Q_n$, so relating Δμ to a true grand-canonical chemical potential
takes a reweighting by $n$ in post-processing. That is not automated yet,
and the cap $n \le M$ must stay above the coverages of interest.

### XRENS: a coverage ladder

`inter_re: {flavor: xrens}` pins each replica at a target composition, so
each replica is a canonical run at one coverage, like Yang's runs, but
neighbouring coverages exchange walkers. A walker entering another replica
has random slots turned into ghosts or real atoms to match the target, and
its energy is re-evaluated (two backend calls per pair). Each replica's
walkers start at that replica's target.

```yaml
init: {start_species: "0 3, 18 3"}       # 6 slots
inter_re:
  flavor: xrens
  composition_targets:                    # columns: X, Ar
    - [5, 1]                              # 1/9 ML on a 3x3 cell
    - [3, 3]
    - [1, 5]
```

No morph move is needed inside the replicas: their compositions are fixed.
The heat capacity of each replica is that coverage's canonical heat
capacity, so one run gives a whole row of Yang's coverage–temperature
diagram.

(surface-output)=
## Output

- **Trajectories** (`<prefix>.traj.*` and snapshots) contain the slab. The
  first $N_\text{fixed}$ atoms of every frame are the fixed ones, in the
  order of `slab_file`, followed by the mobile atoms. Energies in the frames
  are relative to the bare slab.
- **Checkpoints and `.energies`** hold the mobile atoms only, and `n_atoms`
  in their headers counts mobile atoms. The slab is rebuilt from the config
  on restart.
- **`<prefix>.surface.json`** records what post-processing needs:

  | Key | Meaning |
  |---|---|
  | `n_fixed`, `n_mobile`, `fixed_composition` | atom counts |
  | `normal`, `period` | $\hat n$ and $h$ |
  | `slab_bottom`, `slab_top`, `z_lo`, `z_hi` | heights along $\hat n$ |
  | `area`, `region_volume` | $A$ and $V_\text{region}$ |
  | `log_prior_volume` | $\ln \Gamma_0 = N \ln V_\text{region}$ |
  | `e_ref` | bare-slab energy subtracted from all energies |
  | `fingerprint` | hash of slab and region |

## Analysis

`jaxrens analyze` works as for any run. Heat capacities and ensemble
averages are independent of both $\Gamma_0$ and $E_\text{ref}$.

The heat capacity is configurational only. Yang et al. also include the
kinetic term of the free particles, $\tfrac32 k_\text{B}$ per particle. That
constant does not move the peaks, but add it before comparing peak heights.

For **absolute free energies**, such as the surface free energy Riccius et
al. use to compare compositions, add $\ln \Gamma_0$ (`log_prior_volume`),
the momentum integral of the mobile atoms, and $E_\text{ref}$ back in. The
hard-core exclusion volume is not subtracted from $\Gamma_0$.

## Practical notes

- **Termination in reduced units.** The default prior-mass criterion
  judges convergence of the evidence at $\beta = 1$. For LJ in reduced units
  that is $kT = \varepsilon$, which can stop the run above the transitions
  of interest. Use an `iteration` termination instead.
- **Region height.** Keep `region_height` close to the potential cutoff, as
  Yang et al. do. An atom far from everything has exactly constant energy,
  and the resulting ties in dead-point energies spoil the prior-mass
  estimate. If you need a taller region, include `reinsert` so stranded atoms
  get back to the surface.
- **Vacuum gap.** The cell must be at least `slab thickness + region_height
  + cutoff` long along $\hat n$. The resolver warns when the gap is too thin.
- **Periodic images.** Slab cells are often narrow in-plane. For the
  all-pairs LJ backend set `supercell_trafo` so the images cover the cutoff.
  For the 4×4 LJ(111) cell (3.9 σ wide) and a 4 σ cutoff, `[2, 2, 1]` is
  enough.
- **Walkers.** Both papers use 60–80 walkers per mobile atom.

## Limitations

- Grand-canonical results need a reweighting by the number of real atoms
  in post-processing, which is not automated yet (see
  [Semi-grand](#semi-grand-a-chemical-potential-ladder)).
- Ghosts and per-species compositions need contiguous type codes, so for
  now they work with `lj` but not with z-table models such as MACE.
- The slab is rigid. The "flexible" surface atoms proposed by Yang et al.,
  harmonically tethered to their lattice sites, are not implemented.
- The surface moves only displace single atoms; there are no collective
  row or island moves.

[^yang]: M. Yang, L. B. Pártay and R. B. Wexler, *Surface phase diagrams from
    nested sampling*, Phys. Chem. Chem. Phys. **26**, 13862 (2024),
    doi:10.1039/d4cp00050a.

[^riccius]: F. Riccius, K. Reuter, H. H. Heenen and J. Rogal,
    *Finite-Temperature Thermodynamics of Cu(100) Oxidation: Missing-Row
    Reconstruction, Defect States, and Order-Disorder Transition from Nested
    Sampling*, arXiv:2608.12787 (2026).

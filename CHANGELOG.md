# Changelog

All notable changes to `jaxrens` are documented here. The format is loosely
based on [Keep a Changelog](https://keepachangelog.com/). Versions follow
semantic versioning; while in `0.x`, **minor** releases may include breaking
changes and **patch** releases are bug fixes only.

The version is derived from git tags by `setuptools-scm` (tag `v0.1.0` →
version `0.1.0`). To cut a release: add a dated section below, merge to `main`,
then `git tag -a vX.Y.Z`.

## [Unreleased]

### Added
- **Slab nested sampling (`surface:`).** The setup of Yang et al. (PCCP
  2024), as used by Riccius et al. (2026): a fixed slab from
  `surface.slab_file`, a sampling region of `region_height` above it with a
  reflective wall, and vacuum above that. Walkers hold only the mobile atoms;
  the slab is folded into the energy by the new `FrozenEnvironment` backend
  wrapper, and energies are relative to the bare slab. Initial walkers are
  an ideal gas in the region, drawn under the configured constraints, which
  also see the slab. Trajectory frames include the slab (first), and
  `<prefix>.surface.json` records the region, `e_ref` and `log_prior_volume`.
  Canonical, single-population runs only for now.
- **Surface moves** `reinsert` (one atom to a random point of the region),
  `lattice_site` (one atom by a surface lattice vector) and `layer_hop` (one
  atom to a site of the layer above or below, with a configurable registry
  offset). The last two need `surface.lattice`.
- **GMC reflects off the sampling-region wall** in slab runs instead of
  drifting through it and being rejected by the constraint at the end.
- **`shift: true` for the LJ backend**: cut-and-shifted LJ, zero at the
  cutoff, as used by Yang et al.
- **Docs**: a new *Applications* section in the user guide, starting with
  a page on slab nested sampling (`user/applications/surfaces`), and a
  tutorial, LJ adsorbates on LJ(111)
  (`tutorials/05_lj_surface`, files in `examples/tutorials/05_lj_surface/`).

- **Replica exchange and variable composition in slab runs.** A
  `semi_grand` μ ladder (`inter_re: {flavor: semi_grand}` or a semi-grand
  ensemble) and an `xrens` composition ladder now work with `surface:`.
  XRENS replicas start at their own target composition.
- **Ghost species (`surface.ghost_species`)**: mobile slots that interact
  with nothing, so morphs and exchanges change the coverage. The resolver
  checks numerically that the backend ignores them; ghosts get no distance
  floors and are dropped from trajectory frames.
- **`alchemical_morph` `species:` scope**: morph only among the named
  elements. `n_species` is no longer needed with a scope.
- **Per-species `epsilon` / `sigma` lists for the `lj` backend** in the
  config (the backend already supported them).

### Changed
- **`species_swap`, `alchemical_morph`, `reinsert`, `lattice_site` and
  `layer_hop` are no longer adapted.** None of them has a continuous step size, so the adaptation
  only spent trial evaluations on a value the kernel ignores. They now use
  the `adaptive` flag from the layered-moves work and keep their configured
  `step_size`.

### Fixed
- **`minimum_distance` with per-pair floors and a model backend.** The
  threshold matrix was indexed `0..n_species-1`, but model backends (MACE,
  NeuralIL, nequix) use z-table indices as type codes, so building it failed
  with a `KeyError` whenever the codes were not `0..n_species-1`. The matrix
  is now sized by the largest type code.

## [0.8.0] — 2026-11-09

### Fixed
- **Semi-grand replica exchange stored energies with the wrong μ.** Affects
  runs with `inter_re: {flavor: semi_grand}` and two or more replicas;
  pressure RE is unchanged. An accepted swap kept both walkers in their
  runs but overwrote their stored energies with `U − μ_partner · N`, while
  each run went on using its own μ. A swapped walker then carried an energy
  that did not match its run's contour, so later culls could remove the
  wrong walker and the Emax sequence, and with it the evidence and every
  thermodynamic quantity, was biased. Acceptance also compared each walker
  with its own run's Emax instead of the Emax of the run it would enter.
  The swap now works like pressure RE: the two walkers trade runs
  (positions, types and cell), each energy is re-based to the receiving
  run's μ (and, for μPT, its pressure), and each walker must fit below the
  receiving run's Emax. Semi-grand RE results from earlier versions should
  be rerun, and seeded runs are not reproducible against them.
- **Replica-exchange docs.** In `user/concepts/replicas.md` the semi-grand
  section describes the new exchange and why a single walker cannot take
  another run's μ. The Pressure-RENS section no longer says that replicas
  keep their configurations: the walkers move, as the code has always done.

### Changed
- **Replica-exchange code rewritten around one driver and one kernel
  contract.** No config changes. Pressure RE makes the same swap decisions
  as 0.7.0 for the same seed, and semi-grand RE the same as right after the
  fix above (checked once against outputs recorded from the old
  drivers). Breaking for Python-API users of
  `jaxrens.sampling.moves.replica_exchange`:
  - `PressureRENSSwap` and `SemiGrandSwap` are replaced by `EnsembleSwap`
    (pressure RE is the case without μ); build kernels from an
    `InterREConfig` with `make_swap_kernel`.
  - `xrens_replica_exchange_step`, `semi_grand_replica_exchange_step` and
    `perform_swap` are removed; `replica_exchange_step` now takes a
    `SwapWalker` population, the per-run `run_params` dict and the kernel,
    and returns `(walkers, swap_info)`.
  - `SwapKernel.accept` is removed. `propose` returns the walkers that
    would enter each run, with energies already in that run's frame, and
    the driver accepts iff each is below the receiving run's Emax.
- **Ensemble correction defined once.** `backends.ensemble.ensemble_energy`
  (`P·V − μ·N`) is used by both `EnsembleTerm` and the swap re-basing
  (`rebase_ensemble_energy`), so the two cannot drift apart.
- **XRENS:** seeded runs are not reproducible against 0.7.0 (the walker
  draw no longer shares a 3-way key split with the morph). The re-evaluated
  energy now also gets the receiving run's `chemical_potentials` when the
  run has them, and a non-periodic walker is evaluated with `cell=None`
  instead of a zero cell.
- **Swapped walkers take their per-walker state with them.** Besides
  positions, types, cell and energy, an accepted inter-RE swap now also
  moves the fields that describe the configuration: move-specific state
  such as GMC's `direction`, and `max_neighbor_count` / `overflow`.
  Previously these stayed in the slot, so a configuration arriving in a
  run continued its GMC walk with the departed walker's direction. Run
  state (ensemble params, adapted step sizes, acceptance counters) still
  stays with the run; `state.mc_state.RUN_BOUND_FIELDS` lists it. Swap
  decisions are unchanged, but seeded GMC runs with inter-RE are not
  reproducible against 0.7.0.
- **`run_ns_parallel` / `run_ns_multi_gpu`** no longer initialise the NS
  state twice when `inter_re_config` is given: XRENS / semi-grand per-run
  inputs are merged into `ensemble_params_per_run` before the first init.

## [0.7.0] — 2026-10-19

### Added
- **`refresh_direction` option for GMC moves.** `{type: gmc,
  refresh_direction: true}` draws a fresh random direction on every GMC call
  instead of perturbing the stored one, so the direction only persists within
  one `n_reflect` trajectory. Both settings are valid samplers; the flag trades
  GMC's cross-call momentum for faster decorrelation and is mainly a
  diagnostic switch. Default `false` (unchanged behaviour).

### Fixed
- **GMC was not invariant whenever its direction persisted between calls.**
  On rejection the kernel stored minus the *unperturbed* direction instead of
  minus the perturbed direction the trajectory actually used, so the
  perturbation was discarded although the accept/reject decision had been
  made for it. This breaks invariance of the uniform distribution inside the
  contour and drifts walkers to lower energy: NS runs came out too cold. On
  LJ₈ (periodic box, `n_live` 500, GMC 20 steps, `n_extra` 15) the
  configurational temperature was 18 % low and ⟨U⟩ up to 0.4 ε too low
  against canonical MC; with the fix both agree within statistics. The bias
  grows with the number of GMC calls per walker (`n_mcmc_steps`, `n_extra`).
  Seeded GMC runs are not reproducible against earlier versions.
- **Reduced-precision matmuls in periodic backends on GPU.** JAX's default
  float32 matmul precision on GPU is TF32-like, which rounded the cell to
  ~10 mantissa bits in the minimum-image conversion and image shifts of
  `LJBackend`, the shared MIC helper (`backends/geometry.py`), the GNN edge
  builder (`backends/_graph_neighbors.py`, used by MACE/Nequix/NeuralIL) and
  the jax-md fractional-coordinate conversion. Since NS walkers are never
  wrapped, coordinates drift far outside the cell and stored LJ energies were
  off by up to ~0.3 ε. These matmuls now use `precision=HIGHEST`.
- **Species from structure/walker files were not mapped onto the model's
  z-table.** File loaders number species `0, 1, …` in order of first
  appearance, but backends with a z-table (MACE, NeuralIL, Nequix, jax-md)
  expect each element's index in their `atomic_numbers` table. File-loaded
  types are now re-indexed into the backend's table, mirroring
  `start_species`; elements missing from the table, or labels that are not
  element symbols, raise a clear error.

## [0.6.0] — 2026-10-14

### Changed
- **Soft-core and ensemble corrections are additive terms, not wrapper
  backends.** New `jaxrens.backends.hamiltonian`: a flat
  `Hamiltonian(model, terms)` sums one bare model and a tuple of
  `EnergyTerm`s (`SoftCoreTerm`, `EnsembleTerm`). Each layer contributes its
  own energy *and* forces: the model keeps its native `energy_and_forces`
  (e.g. NeuralIL), and each term supplies its own (autodiff of that term
  alone by default; analytic zeros for `P·V − μ·N`). There is no
  `__getattr__` forwarding any more: model metadata is reached via
  `hamiltonian.model` / `unwrap_model(...)`. `EnsembleBackend(...)` and
  `SoftCoreBackend(...)` remain as convenience factories that return a flat
  `Hamiltonian`. `ResolvedConfig.base_backend` is now always a `Hamiltonian`.
- **`interval_units: per_walker` accounts for `run.n_cull`.** A walker-sweep
  is now `n_live` culled walkers, i.e. `n_live / n_cull` iterations, so
  per-walker intervals are scaled by `n_live / n_cull` instead of `n_live`.
  A per-walker config keeps the same prior-mass compression per interval
  when `n_cull` changes; before, every interval (adaptation, temperature
  lag, output, `max_iterations`, …) silently grew `n_cull`-fold.
  `n_cull = 1` configs resolve exactly as before; `n_cull > 1` per-walker
  configs now resolve to `1 / n_cull` of their previous iteration counts.
- **JAX stays capped at `<0.11.2`, now for a different reason.** The flax
  incompatibility that originally motivated the cap is fixed upstream, but
  jax/jaxlib 0.11.2 segfault while compiling a full-slice scatter
  (`x.at[:].add(y)`) inside a multi-device `shard_map` (Shardy partitioner).
  mace-jax's `scatter_sum` uses that pattern, so every multi-GPU MACE run
  crashed at its first compile. 0.11.1 is unaffected.

### Fixed
- **MWG evaluated every move kernel on every MCMC step.** The move index
  was drawn per chain, so under `vmap` (always on: chains, runs) the
  `lax.switch` dispatch lowered to a `select` that ran all kernels — each
  with its own energy/force calls — and kept one result. Every step cost
  the *sum* of all moves rather than their weighted average (~4× slower
  on a MACE rw/volume/gmc mix; no effect for single-move configs). The
  index is now drawn from a key shared by all chains walked in a step —
  across `n_extra` chains, burn-in walkers, and all runs/GPUs of a
  `VmapRuns`/`PmapVmapRuns` job — so only the chosen kernel runs, and GPUs
  stay load-balanced. **Breaking:** `build_mwg`'s `step_fn` now
  requires a `move_key` argument (`step_fn(rng_key, state, emax,
  move_key)`), which must be unbatched under `vmap`; `ns_step` /
  `ns_step_sharded` take an optional `move_key`; `wrap_for_batch` accepts
  `replicated=` on all batchers. Move types are now correlated across
  chains within a step (each chain remains a valid MWG chain). Seeded runs
  are not reproducible against earlier versions.
- **`run.n_cull > 1` never culled more than one walker.** Both NS steps
  always removed a single walker; `n_cull` only reached the temperature
  estimate and termination, where it skewed the assumed prior-mass
  shrinkage.  The steps now cull the `n_cull` highest-energy walkers per
  iteration (contour = the lowest of them), refill each from a distinct
  random survivor, walk the clones alongside the `n_extra` extras, and
  surface all of them as `info["dead_walkers"]` / `worst_indices` /
  `clone_indices` (leading `(n_cull,)` axis; the single-walker keys remain
  as the contour cull).  Trajectory callbacks write `n_cull` dead points and
  `.energies` rows per iteration; HDF5 dead-point groups are keyed
  `"{iter}_{rank}"` when `n_cull > 1`.  The `.energies` header now records
  `n_cull` on every run path, and `Monitor.from_directory` /
  `MonitorCollection` read it back instead of hardcoding 1.  `run.n_cull`
  joins the restart immutables, and the schema rejects
  `2 * n_cull + n_extra > n_live`.  For `n_cull = 1` the cull/clone
  logic is unchanged (seeded runs still differ from 0.5.0 because of the
  MWG move-key fix above).
- **Prior-mass weights now follow pymatnest's `calc_log_a`.** Post-processing
  used `(N - n_cull)/(N + 1 - n_cull)` per dead point — `(N-1)/N` for
  `n_cull = 1`, i.e. one walker too few, a ~`i/N²` drift in `log X` — while
  the in-JIT evidence, `PriorMassTermination` and `TempTermination` each used
  their own approximation.  All of them now share `jaxrens.prior_mass`.
  Re-analysing existing runs shifts thermodynamic observables slightly
  (≈0.2 % temperature scale at `N = 600`), towards pymatnest's values.  The
  final live-point evidence term also uses the arithmetic (not geometric)
  mean of the live likelihoods.
- **Force-based moves (GMC with forces, HMC) dropped the soft-core and
  ensemble terms on backends with native forces.** The wrappers forwarded
  `energy_and_forces` to the model, so NeuralIL runs got bare `U` (no
  `P·V − μ·N`, no soft core) on the force path and bare model forces (no
  soft-core repulsion).
- **NaN forces from the soft-core term under autodiff.** `pairwise_distances`
  now uses a gradient-safe norm, so the zero self-distance diagonal no longer
  poisons gradients.
- **Soft core counted twice on the single-run CLI path.** The resolver
  already added it to `base_backend`; `run_from_config` added it again.
- **Periodic cells with a zero diagonal were evaluated as clusters.** The
  NeuralIL and Nequix backends picked the non-periodic dummy box by testing
  the cell's trace, so valid cells such as the fcc primitive
  `[[0,a,a],[a,0,a],[a,a,0]]` were silently treated as an isolated cluster
  in vacuum. The new `jaxrens.utils.cell.nonperiodic_safe_cell` tests the
  determinant instead.

## [0.5.0] — 2026-09-30

Multi-device parallelization migrated from `jax.pmap` to `jax.shard_map`,
plus run-log additions for reproducibility. No changes to the config schema.

### Added
- **Run logs record the `jaxrens` version.** `jaxrens run` logs the installed
  package version (from `setuptools-scm`), so a log file identifies the build
  that produced it.
- **Run logs record total MCMC steps per iteration.** The "Starting … NS"
  line of every run mode (`run_ns`, `run_ns_parallel`, `run_ns_multi_gpu`,
  `run_ns_sharded`) now also reports `n_extra` and
  `total_mcmc_steps_per_iter = (1 + n_extra) * n_mcmc`.
- **`jaxrens.sampling.mesh`**, holding `build_mesh` (one shared place to
  build the 1-D `Mesh`) and `pmap_like` (a `shard_map` adapter that keeps
  `jax.pmap`'s calling convention, so per-device bodies run unchanged).

### Changed
- **`PmapVmapRuns` and `ShardedSingleRun` use `jax.shard_map` instead of
  `jax.pmap`.** Unlike `pmap`, the wrapped functions compose with `jax.jit`.
  The batcher now builds the `Mesh` once and caches it (`batcher.mesh`)
  rather than rebuilding it on every call. `ShardedSingleRun.wrap_for_batch`
  accepts per-argument `in_specs`, and both batchers' `wrap_for_batch` take
  a `check_vma` flag.
- **`shard_map`'s `check_vma` checker stays off everywhere.** All wrapped
  steps run with `check_vma=False`, matching `pmap`'s old trust-the-caller
  semantics. The checker also traces into backend energy functions (e.g.
  NeuralIL's cutoff `lax.cond`), which aren't VMA-clean. `adjust_step_size`
  still marks its loop carries device-varying with `jax.lax.pcast` inside a
  mapped axis, which is harmless with the checker off.
- **`InterREManager` swap internals.** Swap statistics are now replicated
  across devices via `out_specs=P()` instead of `[0]`-indexing. The pressure,
  XRENS, and semi-grand swap builders now share one parametrized
  implementation instead of three copies.
- **`BatchDescriptor` is now a type alias** (`SingleRun | VmapRuns |
  PmapVmapRuns | ShardedSingleRun`) instead of an abstract base class.
  `isinstance` checks against it still work, but code that subclassed
  `BatchDescriptor` must be updated.
- **Docs.** The concepts pages describe the `shard_map` execution model
  (mesh caching, `pmap_like`, replicated specs, `check_vma`) and document
  `ShardedSingleRun` alongside the other batch descriptors.

## [0.4.0] — 2026-08-26

A leaner `jaxrens validate`, a dedicated `analyze` subcommand for
thermodynamic observables, and five numbered quickstart/advanced tutorials
replace the previous one-off examples. No breaking changes to the config
schema or the public Python API.

### Added
- **`jaxrens analyze <checkpoint>`.** New CLI subcommand computing a
  thermodynamic observable (`heat_capacity`, `partition_function`,
  `free_energy`) over a temperature sweep from a run's checkpoint + dead-point
  energy log (via `Monitor.from_directory`). Writes data first — `--format
  csv` (default, fixed-width aligned columns, meant to actually be read) or
  `--format json` (self-describing, shape-agnostic for a future non-scalar
  observable) — with `--plot` to additionally render the same figure
  `jaxrens plot` would.
- **`jaxrens validate` runs a cheap "plan" phase by default.** The resolver
  is split into `resolve_plan` (topology, path existence, cell-prior/cutoff
  geometry — no backend, no walkers) and the existing full `resolve`
  ("materialize"). Default `validate` now answers the questions people
  actually ask of it in ~0.4s on the LJ example (was ~15s); `--full` still
  builds the backend, places walkers, and evaluates initial energies.
- **RENS-toy backend and moves** (`backends.toy.RENSToyBackend`,
  `sampling.moves.toy_1d`). Reproduces the two-particle periodic 1-D toy
  model of Unglert, Pártay & Madsen, *J. Chem. Theory Comput.* **21**, 7304
  (2025) — a genuinely multi-modal enthalpy surface in `(a, d)`, used to
  demonstrate why replica exchange helps.
- **Five numbered tutorials**, split into Quickstart (`00`–`02`) and Advanced
  (`03`–`04`): a restructured Gaussian-2D walk, a new RENS-toy
  replica-exchange walkthrough, a new non-periodic LJ-cluster heat-capacity
  example (built around `jaxrens analyze`), and the LJ-periodic-NPT / MACE-Sn
  tutorials rewritten as "validate, don't run" pages — real,
  physically-motivated parameters with prose on why each is set the way it
  is, not demo defaults.
- **`run.n_cull > 1` unvalidated-feature marker.** `Monitor.from_directory`
  and `postprocess.collection` hardcode `n_cull=1` when reconstructing
  prior-mass weights from disk; a config with `n_cull > 1` now trips
  `jaxrens.unvalidated.warn_unvalidated`, since every downstream
  `analyze`/`plot` observable would otherwise be silently wrong.
- **`jaxrens plot` on `.energies` now auto-discovers replica siblings.**
  Pointing at any one `<prefix>.runNN.energies` file overlays every replica
  in one figure with a legend, instead of plotting just the file named.
  RE-swap acceptance now renders as one stacked lane per adjacent pair
  instead of overlaid in a single `[0, 1]` band.
- **`docs/reference/files.rst`** and a new Sphinx extension
  (`docs/_ext/yaml_schema.py`) rendering the full YAML config reference
  directly from the pydantic schema, alongside substantially expanded
  `Field` descriptions across every `cli/schema/*.py` module.
- **`docs/dev/contributing.md`: AI-assisted contributions.** Explicitly
  permits agent-assisted code (Claude, Codex, Copilot, …) under the same
  review bar as any other contribution.

### Changed
- **`docs/reference/notation.md`: H / L / β precision fix.** `H` is no
  longer flatly called "the Hamiltonian" — it's ensemble-dependent (energy /
  enthalpy / grand potential); `L = e^{-H}` is now stated as fixed and
  temperature-independent, with a new `β` entry correctly attributing the
  canonical-ensemble reweighting to postprocessing only, never the NS run
  itself.
- **`docs/dev/install.md` no longer bundles `dev` into every backend
  extra.** `pip install -e ".[mace]"` etc. now install just what they say;
  `pip install -e` is additive, so the base `.[dev]` step's tooling stays
  installed regardless.
- **`mace-jax` dependency reverted to upstream** `ACEsuit/mace-jax@main`
  (from the `nunglert/mace-jax@fixes` fork pin).
- **Figure-generation scripts split** (`docs/_static/figures/generate.py` →
  `_common.py` / `generate_concepts.py` / `generate_treemap.py` /
  `generate_tutorials.py`) and their JAX loops batched via
  `jax.lax.map(..., batch_size=...)` to avoid OOM on the tutorial figures.
- CI: removed the global pytest `addopts` flag from the workflow configs.

### Fixed
- **LJ cutoff-vs-cell-prior warning no longer fires for non-periodic
  backends**, where periodic images (and hence the check) don't apply.
- **Beartype errors from `NSCallback` typing** in
  `sampling/nested_sampling.py` / `run_loop.py`.

## [0.3.0] — 2026-08-24

Multi-component sampling gets two purpose-built moves, the codebase grows a way
to mark code that has never been validated in a production run, and the
top-level module layer is dissolved. Note the **breaking changes** below: two
move types and four import paths are gone.

### Added
- **Species-swap move (`type: species_swap`).** Exchanges the identities of two
  atoms of *different* species at fixed composition and geometry — the
  productive degree of freedom for alloys, where a displacement move has to
  tunnel through a barrier to achieve what one swap does directly. The pair is
  drawn unlike *by construction* (species pairs weighted by `n_s · n_t`), so no
  backend evaluation is wasted on a same-species draw and the acceptance rate
  is not capped by the composition. `species: [Ge, Si]` restricts the exchange
  to named elements.
- **Species-scoped GMC moves.** A `gmc` move can be restricted to one
  sublattice, with the reflection normal projected onto the moving subspace.
  Scoped moves are auto-named so they stay distinguishable in the monitor
  columns, the adaptation diagnostics, and `adaptation.resolve_for` overrides.
- **Unvalidated-feature markers (`jaxrens.unvalidated`).** A decorator and
  registry for code that ships but has never been exercised in a production
  simulation — orthogonal to test coverage, which is why it is not a
  `# pragma: no cover`. Each marker records *what specifically* is not trusted
  and what run would clear it, warns once per feature on first call, and is
  enumerable via `REGISTRY`. `JAXRENS_UNVALIDATED=ignore|warn|error` selects the
  policy; `error` gives a production campaign a hard guarantee that nothing
  unvalidated was touched. Currently applied to the HMC, sweep, morph, swap and
  XRENS move builders and the nequix backend factory.
- **`--require-backends` for the test suite.** Optional backends normally
  degrade to skips when absent, and skips do not change the exit code — so a
  soft install failure could report green. CI now names the backends it
  installed (`--require-backends=all`, or `JAXRENS_REQUIRE_BACKENDS`) and any
  that are not importable abort the session before a test runs.
- **MACE model conversion** documentation, a `mace-convert` extra, and a
  dedicated tutorial (`examples/tutorials/01_mace_run.py`), plus a
  troubleshooting page in the user guide.

### Changed
- **Optional-backend import guards now catch `OSError`, not just
  `ImportError`.** A backend can install cleanly and still fail at import when a
  native library is missing (mace-jax dlopens `libcue_ops.so`, which needs
  `libcuda.so.1`). The narrow guard let that escape and take down every importer
  of the module — including the default test suite, which deselects the backend
  but still collects it. A broken native install now degrades to
  `is_available() == False`.
- **Walker-state contract unified at the IO boundary.** `WalkerState.from_record`
  plus format helpers replace the dual-branch handling in `io/formats.py`;
  writers and the monitor now pass typed `WalkerState` throughout. On-disk keys
  are unchanged. Replica-exchange swap dicts remain a deliberately distinct,
  documented protocol.
- **jaxtyping annotations** extended across `sampling/`, `state/`, and the
  replica-exchange code.
- **XLA GPU autotuning pinned to level 0 by default** (`JAXRENS_XLA_AUTOTUNE`
  to override), avoiding effectively unbounded JIT compile times.
- **Module-level JAX constants replaced with numpy** in `init/rejection.py` and
  `init/cells.py`. A module-level `jnp.int32(0)` executes a JAX op at import,
  forcing a backend up — including a CUDA probe that errors on GPU-less nodes —
  and defeating `JAXRENS_SKIP_RUNTIME_CHECKS=1`.
- **Error messages expanded** across 15 modules: 22 terse messages now say what
  the value is for and how to fix it.
- **Test suite restructured** to mirror the package: one directory per
  subpackage, `log_io/` → `io/` (with a `tests/__init__.py` so it no longer
  shadows the stdlib `io`), and `data/` + `fixtures/` consolidated into
  `_assets/`. Backend suites that previously ran under any selection now carry
  a module-level `pytestmark`.
- **README** rebuilt around the project logo, with a runnable quick start.

### Removed
- **BREAKING — `alchemical_shift` move type.** It proposed a *rigid translation
  of the whole cell*, which leaves the energy of any translation-invariant
  potential exactly unchanged. Every production backend is translation
  invariant, so the move accepted ~100% of proposals, changed nothing but the
  origin, burned one full energy evaluation per proposal, and fed a meaningless
  100% acceptance rate into step-size adaptation. Its tests only passed because
  they used an absolute-position harmonic toy potential.
- **BREAKING — `single_atom_swap` move type.** Superseded by `species_swap`. It
  drew two atom indices uniformly and force-rejected same-species draws *after*
  the energy call, wasting `Σ_s x_s²` of all evaluations — 50% for an equimolar
  binary, ~97% for a single solute in 63 host atoms. Migrate to
  `type: species_swap`; note the reported acceptance rate will rise, because the
  old move counted a like-pair draw as a rejection.
- **BREAKING — top-level `jaxrens.base` and `jaxrens.types`.** `MoveInfo` moved
  to `jaxrens.sampling.base`, the `TrajectoryWriter` protocol to
  `jaxrens.io.trajectory`, and the `NSCallback` protocol to
  `jaxrens.sampling.run_loop` (both now `@runtime_checkable` and used as real
  annotations). The unused `StepFn` protocol, the stale `EnergyFn` protocol
  (superseded by `backends.base.EnergyBackend`), and all of `jaxrens.types` are
  deleted.
- **BREAKING — `postprocess.steinhardt` and `postprocess.uncertainty`.**
  Steinhardt order parameters and post-run trajectory uncertainty annotation
  have moved out of jaxrens.

### Fixed
- **`run_ns` single-run path**, and `_check_initial_constraints` against the
  changed types contract.
- **Positional `BackendResult` access** in the CLI resolver, the last
  tuple-style access left from before the typed-result refactor.

## [0.2.1] — 2026-07-07

Bug-fix release for the restart and sharded / multi-replica start paths. No
new features or config changes.

### Fixed
- **Restart now takes precedence over other init modes.** An auto-discovered
  checkpoint (or an explicit `init.restart_file`) could be shadowed when a
  `start_walker_set` / `start_species` / `start_config_file` was also present:
  the resolver checked `start_walker_set` before `restart_file`, and checkpoint
  auto-discovery injected `restart_file` without clearing the competing init
  fields. A resumed run could silently re-initialise from scratch instead of
  from the checkpoint. Restart is now resolved first, and auto-discovery clears
  the other init modes.
- **Sharded runs no longer re-run initial burn-in on restart.**
  `run_sharded_from_config` executed the burn-in walk unconditionally, throwing
  away the checkpointed walkers' equilibration. Burn-in is now skipped when a
  restart state is present, and the restart state is threaded through to the
  sharded run.
- **Correct initial energies and constraint checks on the batched paths.**
  `initial_types` is now carried as a per-walker `(n_live, n_atoms)` array
  throughout the resolver; the initial-energy finalize seam and the
  initial-constraint check map it over the walker (and replica) axes alongside
  positions/cells instead of closing over a single shared `(n_atoms,)` vector.
  This fixes `vmap`/`pmap` rank errors in the multi-replica and sharded
  initial-energy compute and lets composition vary per replica (semi-grand μPT
  / alchemical).

## [0.2.0] — 2026-06-25

Adds composable constraints and a semi-grand μPT ensemble, fixes a periodic
neighbor-graph correctness bug, and retires the `ns.inp` migration path. Note
the **breaking changes** below (`run.pressure` and `migrate-ns-inp` removed).

### Added
- **Semi-grand μPT ensemble.** New `ensemble: {type: semi_grand}` spec taking a
  per-species `chemical_potentials` vector (plus optional `pressure`); the
  backend applies `H = U + P·V − μ·N`. Works for a single run or fanned out
  across replicas, with chemical potentials threaded through the generic
  `ensemble_params` dict end-to-end.
- **Composable configuration-constraints framework** (`constraints/`):
  minimum-interatomic-distance and cell-geometry constraints, gated centrally
  in the MWG move kernel via a flexible `mutates`/`depends_on` contract.
- **Step sizes persisted across restarts.** Checkpoints now store adapted
  per-move step sizes; a resumed run continues from the converged step instead
  of re-running burn-in adaptation from the configured initial step.

### Changed
- **Ensemble parameters are now fully generic.** All ensemble corrections flow
  through a single per-run `ensemble_params` dict from resolver to runtime;
  `NSConfig` no longer carries ensemble-specific fields. Initial-energy
  computation is unified to use the same dict, so resolved energies match the
  NS loop by construction.
- **Trajectory atoms are wrapped into the cell by default** (`output.wrap_atoms`
  now defaults to `True`); both the extxyz and h5 writers honor it. Atoms drift
  arbitrarily far from the cell over a run, so unwrapped output was rarely
  useful. Set `wrap_atoms: false` to keep absolute Cartesians.
- **Backend dependency `ImportError`s** now name the install extra
  (`pip install '.[mace]'`, etc.) instead of only echoing the import failure.
- `mace-jax` dependency rewired to the maintained fork.
- Internal refactors: unified pytree-registration helpers, an h5-logger
  lifecycle base class, deduplicated move/cell/softcore helpers, and a
  consolidated initial-energy path.

### Removed
- **`run.pressure`** (breaking). Use `ensemble: {type: npt, pressure: …}`.
- **`ns.inp → YAML` migration** (breaking): the `migrate-ns-inp` CLI
  subcommand and the `cli/migrate.py` + `cli/parser.py` modules.

### Fixed
- **Periodic neighbor-graph correctness in the GNN backends** (MACE/nequix):
  atoms are now wrapped into the unit cell before supercell neighbor search.
  Previously, atoms that had drifted out of the cell could silently lose edges
  and yield a wrong, origin-dependent energy. No-op for non-periodic systems.
- **`format: h5` trajectories** no longer crash at writer construction
  (`H5TrajectoryWriter` now accepts the `wrap` argument the run path passes).

## [0.1.0] — 2026-06-22

First deliberately versioned release. Prior development was never tagged; this
draws the line and switches the package version over to git tags.

### Added
- JAX-based nested sampling for atomistic systems.
- YAML config pipeline (`cli/`): pydantic `schema/` → `resolve.py` runtime
  dataclasses → `run.py` callback/writer wiring, plus `migrate.py` to port
  legacy `ns.inp` configs into the new schema.
- Pluggable potential backends behind a typed `BackendResult` boundary
  (mace-jax, NeuralIL, nequix, jax-md), selected via optional-dependency
  extras.
- Pluggable `TrajectoryWriter` implementations (`extxyz` / `h5` / `none`) in
  `io/trajectory.py`.
- Post-hoc uncertainty evaluation.

### Changed
- The package version is now derived from git tags (`setuptools-scm`) instead
  of a hardcoded literal; `jaxrens.__version__` reads installed package
  metadata via `importlib.metadata`.

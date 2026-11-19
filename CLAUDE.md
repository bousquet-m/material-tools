# CLAUDE.md — `lib` branch

Guidance for an AI agent working in this repository.

## What this repo is

Tools for building/validating machine-learned interatomic potentials (MLIPs) and
analyzing the trajectories they produce. Every tool was **packaged from an
existing working research script** and regression-checked against that original.

This branch (`lib`) exposes each tool as **importable functions**, for notebooks
and scripts. The `main` branch (the default) has the identical tools as argparse command-line
programs. The two are maintained in parallel — a change to one usually needs the
same change to the other.

## Ground rules for changing anything here

1. **Preserve the method.** These modules encode the author's science. Do not
   "improve" an algorithm, change a default, or swap a numerical approach unless
   explicitly asked. Packaging work means lifting hardcoded values to arguments
   and removing dead code — not redesigning.
2. **Regression-check every change.** The pattern used throughout: run the
   original script (or a verbatim inline reimplementation of its maths) and the
   function on the same input, then compare arrays. Converters should match
   **byte-for-byte**; numerical tools to floating-point precision. Do not commit
   a behavioral change you have not measured.
3. **Never hardcode a path, an element, or a simulation box.** Inputs are
   arguments. This is the single most important invariant in the repo.
4. **Flag approximations instead of hiding them.** Every module has an
   `Assumptions / hardcoded defaults` block in its docstring. If you add or
   change an approximation (a cutoff, a window, a normalization), say so there
   and in the commit message.
5. **Mirror changes to the `main` branch** and keep function names/signatures in
   step where practical.

## Environment and importing

Python 3 with `numpy`, `ase`, `matplotlib`; `scipy` additionally for
`analysis/dos.py`. Confirm before running:

```python
import numpy, ase, matplotlib  # ase is the hard dependency
```

These are **plain modules, not an installed package** (no `__init__.py`, no
`setup.py`). Put the directory on `sys.path` and import by module name:

```python
import sys
sys.path.insert(0, "/path/to/mlip-analysis/analysis")
from gofr import run, gofr_figure
```

**Import sibling modules by name, not by file path** — `structure_factor`
imports `gofr`, and `xray_pdf` imports both, so the *directory* must be on
`sys.path`. Loading a module via `importlib.util.spec_from_file_location` will
break those sibling imports. For headless plotting set `MPLBACKEND=Agg`.

## The shared API contract

- Compute functions **return** arrays/dicts; they do not show or save anything.
- Figures come from a separate `*_figure(...)` which **returns** a matplotlib
  `Figure` — you call `.savefig()` / `plt.show()` yourself.
- `write_dat(...)` writes the whitespace `.dat` table (one `#` header, numeric
  columns first, so `np.loadtxt(..., usecols=...)` works).
- Most tools take datasets as a `{label: path}` dict so several can be compared
  in one call. A path may be a file, a glob, or a directory matched
  **non-recursively** against `pattern` (default `*.xyz`) — deliberately, so an
  unrelated trajectory in the same folder is not silently averaged in.
- `cell=` is **required when frames carry no `Lattice`** (plain `.xyz` usually
  doesn't). There are no fallback boxes; functions raise instead of guessing.

```python
from gofr import run, gofr_figure
datasets = run({"AIMD": "aimd/", "ML": "ml/"}, cell=(10.08,)*3, r_max=5, nbins=100)
fig = gofr_figure(datasets)          # returns a Figure; you save/show it
```

## What each module does — and what it cannot do

### `analysis/gofr` — radial distribution g(r)
`run`, `compute_gofr`, `gofr_figure`, `write_dat`, plus `collect_files` /
`detect_species` (reused across the repo).
Returns `{"r", "species", "partials": {(a,b): (mean, std)}, "total": (mean, std)}`.
- **Cannot** find a species absent from the *first frame* of each file —
  `detect_species` reads only frame 0, so an element appearing later is missed.
- `r_max` must be ≤ min(box)/2 or the normalization degrades (not enforced).
- `taper=True` is a **cosmetic** blend of g(r)→1 near `r_max`, off by default; it
  hides finite-box tail noise. Don't enable it and then quote the tail.
- Triclinic cells are fine from a frame's `Lattice`; the `cell=` argument itself
  only expresses an orthorhombic box.

### `analysis/adf_corner_edge` — M–X–M corner vs edge angular distribution
`run`, `compute_adf`, `frame_angles`, `adf_figure`.
- **Requires `bridge != vertex`** and raises `ValueError` otherwise — corner/edge
  sharing is meaningless for one element.
- **Cannot** infer which species is the bridge; you must pass both.
- Coordination is a **single fixed cutoff** (`cutoff`, default 2.5 Å), not
  Voronoi or smooth coordination. Face-sharing is lumped in with edge.

### `analysis/structure_factor` — X-ray interference k·i(k), two ways
`run`, `compute_direct` (k-space sum from positions), `compute_ft` (FT of the
partial g(r)), `cromer_mann`, `partial_sk_from_gr`, `sk_figure`.
- **Cannot handle elements without Cromer–Mann coefficients.** `CM_PARAMS`
  contains **only In and O** (verified from the source scripts); anything else
  raises. To extend, take coefficients **from the International Tables for
  Crystallography** — *never* invent or recall them.
- **X-ray weighting only** — no neutron scattering lengths.
- `compute_direct` treats the cell as **orthorhombic** (k = 2πn/L per axis).
- `compute_direct` cost scales roughly as (k_max·L)³ × N_atoms × N_frames; use
  `sample=` on long trajectories.
- Its spherical binning offsets bin edges by dk/2 on purpose — degenerate
  k-shells otherwise sit on a bin edge and split by float rounding. Don't
  "simplify" that away.

### `analysis/xray_pdf` — real-space X-ray PDF G(r)/T(r), two ways
`run`, `analyze`, `inverse_ft_Gr`, `point_atom_Gr`, `pdf_figure`.
Returns `{"r", "G_rig", "T_rig", "G_pa", "T_pa"}`.
- The point-atom (Z-weighted) curve **is** the approximation — the point is
  comparing it against the rigorous one. Don't present it as the reference.
- Inherits every `structure_factor` limit (In/O only, X-ray only).
- `analyze` computes g(r) **once** and derives k·i(k) from those partials; don't
  reintroduce a second call to `compute_ft` (it doubles the work for an identical
  result).
- The inverse transform is truncated at `kmax`; the Lorch window (default on)
  suppresses the resulting ripples at the cost of mild broadening.

### `analysis/msd` — mean-squared displacement + diffusion
`run`, `compute_msd`, `msd_for_file`, `diffusion_coeff`, `msd_figure`.
- **Single time origin** (frame 0), not a windowed/multi-origin average — noisier
  at long t. Intentional, matching the source script.
- Unwrapping **assumes no atom moves more than half a box between consecutive
  frames**; sparsely-sampled trajectories silently give wrong MSDs.
- Frames must be time-ordered; `dt` is used only when frames carry no time.
- `diffusion_coeff`'s `fit_range` is a **judgement call** — pick the linear
  diffusive regime, not the ballistic start. No automatic regime detection.

### `analysis/density_profile` — planar density profile
`run`, `compute_profile`, `profile_figure`, `box_lengths_orthorhombic`.
- **Orthorhombic cells only.** A tilted cell **raises** rather than being
  approximated — binning a Cartesian axis is ill-defined for a triclinic box.
  (`ml/convert/xyz2ext` preserves LAMMPS tilt factors, so extxyz from that path
  can legitimately be triclinic.)
- 1D planar profiles only — no radial or cylindrical profiles.

### `analysis/vdos` — vibrational DOS
`run`, `compute_vdos`, `autocorrelation_fft`, `gauss_smooth`, `vdos_figure`.
- **`dt` is in ATOMIC UNITS** (1 a.u. = 0.02418885 fs), not fs or ps — the
  easiest mistake to make here. Output frequency is cm⁻¹.
- **Uses only one trajectory**; a multi-file input warns and uses the first.
- **Loads every frame into memory**; cannot stream a very large trajectory.
- Needs no velocities (positions suffice, hence the freq² factor).

### `analysis/dos` — electronic DOS
`run`, `dataset_dos`, `load_dos`, `dos_figure`.
- **Not a trajectory tool** — reads QE `dos.dat`-style text (energy, dos[, idos]).
  It cannot read other codes' formats and does **not** compute a DOS.
- **Not projected/PDOS-aware** — total-DOS column only.
- Ensemble averaging assumes a shared energy grid; differing grids are
  interpolated onto the first.
- `sigma` broadening assumes a **uniform** energy grid.

### `ml/convert/` — format conversion
Two deliberately separate paths: xyz→extxyz for QE workflows, LAMMPS readers for
dump files. Do not merge them.

- `xyz2ext` — `convert_tree`, `convert_folder`, `parse_lammps_data`,
  `mass_to_symbol`. Batch over **numbered subfolders**, each `nvt.xyz`→extxyz with
  `config_type` = folder name and the cell from that folder's LAMMPS data file.
  **Cannot** work on a single loose file; needs the data file. Integer species
  columns are mapped via the data file's `Masses` (closest standard weight).
- `xyz_to_extxyz` — `convert_xyz_to_extxyz`; adds a **cubic** lattice only.
- `surface_xyz2extxyz` — `convert_slab_to_extxyz`. **Cannot** read data files
  whose `atom_style` ASE doesn't support (e.g. `atomic/kk` fails).
- `lammps_to_xyz` — `convert_lammpstrj_to_xyz`, hand-rolled parser that
  **assumes ATOMS columns are (id, type, x, y, z) by position**; other column
  orders are not auto-detected.
- `surface_lammps2extxyz` — `convert_traj_to_extxyz` via ASE, velocities preserved.
- `xyz2lammps` — `convert_xyz_to_lammps`; wraps into the given cell.

**A LAMMPS dump stores integer atom types, not elements.** Both LAMMPS readers
therefore take an **`elements` list** giving the element per type, in order.
There is nothing to "read" from the file — if you don't know the order, ask;
don't guess.

```python
from lammps_to_xyz import convert_lammpstrj_to_xyz
convert_lammpstrj_to_xyz("melt.lammpstrj", "melt.xyz", ["In", "O"])
```

### `ml/dataset/` — dataset curation
`config_add.add_config_type`, `config_remove.remove_config_types`,
`count_configs.count_config_types`, `config_avg.energy_stats`,
`train_split.split_train_test` / `split_file`.
- All **`config_type`-driven**; frames lacking it fall into `unknown`/`<none>`
  and these become much less useful — tag first.
- `energy_stats` parses comment lines directly (no ASE) and auto-detects any key
  containing "energy"; it returns
  `data[key][config_type] -> [(total, per_atom), ...]` (you aggregate).
- `split_train_test` is reproducible via `seed` and stratifies **only** by
  `config_type`.

### `ml/mace/` — MACE-specific
- `energy_parity` — `run`, `energies_per_atom`, `error_stats`, `parity_figure`,
  `write_dat`. Per-atom predicted-vs-reference energies; `run` returns
  `{"ref","pred","config_types","stats","fig"}` with stats in **eV/atom**
  (reports are usually quoted in meV/atom). Defaults to `MACE_energy` vs
  `REF_energy` but works for any potential via `pred_key`/`ref_key`. **Assumes
  the two series are aligned one-to-one** and raises if counts differ. Does
  **not** do force or stress parity.
- `plot_ace_descriptors` / `plot_descriptors_multi` — `run`,
  `load_descriptor_matrix` / `load_one`, `pca_2d`, `read_labels`,
  `build_overlay_sets`, `load_all`. **Require the selector's `.npy` format**: a
  1-D object array of dicts (species → 1-D vector); any other layout raises. The
  paired extxyz is optional and only supplies `config_type` labels for overlays.
  The multi version fits PCA on the **concatenation** of all datasets, so adding
  a dataset changes the basis (that is the point — the comparison is only
  meaningful on a shared basis).

## What is NOT in this repo

- System-specific one-off scripts and paper-figure generators (deliberately excluded).
- Neutron scattering, projected DOS, force/stress parity, multi-origin MSD,
  radial density profiles.
- Cromer–Mann coefficients for anything but In and O.
- The active-learning selector itself and several still-unpackaged scripts
  (an extxyz-compare/PCA family, structure-generation utilities, a QE output
  reader). Their absence is a backlog, not a design statement.

## Housekeeping

- `.gitignore` excludes trajectories, descriptors and outputs (`*.xyz`,
  `*.extxyz`, `*.npy`, `*.dat`, `*.png`, …). **Do not commit data** — and note
  that tool output is ignored by design, so don't be surprised it isn't staged.
- Moving a module between directories will break sibling imports
  (`structure_factor`/`xray_pdf` → `gofr`); keep related modules together.

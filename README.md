# materials-tools — `lib` branch

Tools for building and validating machine-learned interatomic potentials (MLIPs)
and for analyzing the atomistic trajectories they produce.

**This branch exposes every tool as importable functions**, for use in notebooks
and your own scripts. The `main` branch (the default) ships the same tools as command-line
programs.

Every function takes its inputs as arguments — no hardcoded paths, no hardcoded
elements. Species are read from the structure wherever the file format carries
them. System-specific one-off scripts and paper-figure generators are
deliberately **not** in this repo.

## Requirements

Python 3, `numpy`, `ase`, `matplotlib`; `scipy` for `analysis/dos.py`.

## Usage

The modules are plain files (no package install). Put the directory you want on
`sys.path` and import:

```python
import sys
sys.path.insert(0, "/path/to/mlip-analysis/analysis")

from gofr import run as gofr_run, gofr_figure
datasets = gofr_run({"AIMD": "aimd/", "ML": "ml/"}, cell=(10.08,)*3)
fig = gofr_figure(datasets)
```

Modules within a directory import each other (`structure_factor` uses `gofr`;
`xray_pdf` uses both), so add that directory to `sys.path` rather than importing
by file path.

## Conventions

- Compute functions **return arrays/dicts**; figures come from a separate
  `*_figure(...)` function that returns a matplotlib `Figure` (nothing is shown
  or saved for you). `write_dat(...)` writes the whitespace `.dat` table.
- Datasets are given as a `{label: path}` dict so several can be compared.
  A path may be a file, a glob, or a directory matched against `pattern`.
- A cell is read from the frame's `Lattice` when present; otherwise `cell=` is
  **required**. There are no fallback boxes.
- Every module's docstring has an **"Assumptions / hardcoded defaults"** section
  listing the approximations it makes. Read it before trusting a number.

## `analysis/` — structure, dynamics, spectra

| Module | Key functions |
|---|---|
| `gofr` | `run`, `compute_gofr`, `gofr_figure`, `write_dat` — every partial g_AB(r) + number-weighted total, species auto-detected. |
| `adf_corner_edge` | `run`, `compute_adf`, `adf_figure` — M–X–M angles split corner vs edge by shared-bridge count; `bridge`/`vertex` explicit. |
| `structure_factor` | `run`, `compute_direct`, `compute_ft`, `cromer_mann`, `partial_sk_from_gr`, `sk_figure` — X-ray k·i(k) two ways. |
| `xray_pdf` | `run`, `analyze`, `inverse_ft_Gr`, `point_atom_Gr`, `pdf_figure` — real-space X-ray G(r)/T(r), rigorous vs point-atom. |
| `msd` | `run`, `compute_msd`, `msd_for_file`, `diffusion_coeff`, `msd_figure` — unwrapped per-species MSD + Einstein D. |
| `density_profile` | `run`, `compute_profile`, `profile_figure` — planar ρ(axis) in g/cm³ + number density (orthorhombic only). |
| `vdos` | `run`, `compute_vdos`, `autocorrelation_fft`, `gauss_smooth`, `vdos_figure` — VDOS from the position ACF × freq². |
| `dos` | `run`, `dataset_dos`, `load_dos`, `dos_figure` — QE `dos.dat` broadening, ensemble mean±std, energy shift. |

```python
# X-ray structure factor, both methods
from structure_factor import run
res = run({"amorph": "cells/*/*.xyz"}, method="both", cell=(10.11,)*3, kmax=15)

# MSD then a diffusion coefficient over the linear regime
from msd import run as msd_run, diffusion_coeff
t, m = msd_run({"run": "traj.xyz"}, cell=(10.085,)*3, dt=0.001)["run"]
D, slope = diffusion_coeff(t, m["O"], (0.2, 2.0), dim=3)
```

## `ml/` — potential training support

### `ml/convert/` — format conversion
Two separate paths by design: **xyz→extxyz** feeds QE workflows, the **LAMMPS**
functions handle dump files.

| Module | Key functions |
|---|---|
| `xyz2ext` | `convert_tree`, `convert_folder`, `parse_lammps_data`, `mass_to_symbol` — per-folder `nvt.xyz`→extxyz with `config_type` + cell; integer species mapped to elements via the data file's `Masses`. |
| `xyz_to_extxyz` | `convert_xyz_to_extxyz` — single xyz → extxyz with a cubic lattice. |
| `surface_xyz2extxyz` | `convert_slab_to_extxyz` — slab xyz + LAMMPS `.data` box → extxyz. |
| `lammps_to_xyz` | `convert_lammpstrj_to_xyz` — LAMMPS dump → plain xyz. |
| `surface_lammps2extxyz` | `convert_traj_to_extxyz` — LAMMPS dump → extxyz via ASE, velocities preserved. |
| `xyz2lammps` | `convert_xyz_to_lammps` — xyz → LAMMPS data, wrapped into the cell. |

A LAMMPS dump stores **integer atom types, not elements**, so both LAMMPS
readers take an `elements` list giving the element per type, in order:

```python
from lammps_to_xyz import convert_lammpstrj_to_xyz
convert_lammpstrj_to_xyz("melt.lammpstrj", "melt.xyz", ["In", "O"])
```

### `ml/dataset/` — dataset curation

| Module | Key functions |
|---|---|
| `config_add` | `add_config_type` |
| `config_remove` | `remove_config_types` |
| `count_configs` | `count_config_types`, `get_type` |
| `config_avg` | `energy_stats`, `parse_comment`, `iter_frames`, `mean`, `stdev` |
| `train_split` | `split_train_test`, `split_file` — ≥1 of each `config_type` in test |

### `ml/mace/` — MACE-specific

| Module | Key functions |
|---|---|
| `energy_parity` | `run`, `energies_per_atom`, `error_stats`, `parity_figure`, `write_dat` — per-atom predicted-vs-reference energies, MAE/RMSE in meV/atom. |
| `plot_ace_descriptors` | `run`, `load_descriptor_matrix`, `pca_2d`, `read_labels`, `build_overlay_sets` — PCA map + per-species norms for one selector output. |
| `plot_descriptors_multi` | `run`, `load_all`, `load_one`, `pca_2d` — several selector outputs on a common PCA basis. |

```python
from energy_parity import run
res = run("validation.extxyz")          # defaults: REF_energy vs MACE_energy
print(res["stats"])                      # {'mae','rmse','max','n'} in eV/atom
```

## Provenance

Each tool was packaged from an existing working script and **regression-checked
against that original** on real data before being committed — converters and
dataset utilities reproduce their originals byte-for-byte, and the numerical
tools match to floating-point precision. Where packaging required a genuine
change (de-hardcoding element maps, refusing tilted cells, removing a bin-edge
rounding artifact in the k-space sum), it is called out in the module docstring
and in the commit that introduced it.

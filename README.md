# materials-tools

Tools for building and validating machine-learned interatomic potentials (MLIPs)
and for analyzing the atomistic trajectories produced. 

I made many of these tools throughout the course of my PhD and finally got around to generalizing them for others to use. More tools will probably be added as I do more things. 

I have packaged the tools in two ways. The main branch has every tool in a stand-alone command line program, while the lib branch ships the some tools as
importable functions for notebooks and scripts:

```bash
git checkout lib    # from gofr import run; run({"run": "traj.xyz"}, cell=(10,)*3)
```

The two branches are maintained in parallel — a change to one usually needs the
same change to the other.

Every tool takes its inputs as arguments. Species are read from the structure wherever the file format carries
them. System-specific one-off scripts and paper-figure generators are
deliberately **not** in this repo. Those can be found on qresp. 

## Requirements

Python 3, `numpy`, `ase`, `matplotlib`; `scipy` for `analysis/dos.py`.
Most tools read anything ASE can read (`.xyz`, `.extxyz`, LAMMPS dumps).

## Conventions

- Each tool is a unique script that contains computaion and plotting ; `--no-plot`
  skips the figure, `--save-fig` writes a PNG instead of showing it.
- Numeric output is a whitespace-delimited **`.dat`** with one comment `#` header line
  and numeric columns first. Using `np.loadtxt(..., usecols=...)` should work.
- Datasets are given as `--input LABEL=PATH` (repeatable) so several can be
  overlaid for comparison. `PATH`  is generic and may be a file, a glob, or a directory matched
  non-recursively against `--pattern`.
- Since i work on materials a unit cell is read from the frame's `Lattice` when present (standard extxyz format); otherwise `--cell`
  is **required**.
- Every tool's docstring has an **"Assumptions / hardcoded defaults"** section
  listing the approximations it makes. Read it before trusting a number.

## `analysis/` — structure, dynamics, spectra

| Tool | What it does |
|---|---|
| `gofr.py` | Radial distribution g(r): every partial g_AB(r) plus the number-weighted total, species auto-detected. Optional cosmetic Lorch-style taper (off by default). |
| `adf_corner_edge.py` | M–X–M angular distribution split into corner- vs edge-sharing, by how many bridge atoms two vertex atoms share. `--bridge`/`--vertex` are explicit. |
| `structure_factor.py` | X-ray interference function k·i(k) **two ways**: a direct k-space sum over periodic k-vectors, and a Fourier transform of the partial g(r). Cromer–Mann form factors, Ashcroft or Faber–Ziman normalization. |
| `xray_pdf.py` | Real-space X-ray PDF G(r)/T(r) **two ways**: rigorous (inverse-FT of k·i(k)) vs the Z-weighted point-atom approximation — the comparison shows the error of the shortcut. |
| `msd.py` | Per-species mean-squared displacement with minimum-image unwrapping; optional Einstein self-diffusion coefficient over a chosen fit window. |
| `density_profile.py` | Planar per-species mass density ρ(axis) in g/cm³ plus number density. Orthorhombic cells only (tilted cells are refused, not approximated). |
| `vdos.py` | Vibrational DOS from the FFT of the position autocorrelation (× freq²), Gaussian-smoothed; total and per-species. `--dt` is in **atomic units**, output in cm⁻¹. |
| `dos.py` | Electronic DOS from Quantum ESPRESSO `dos.dat`: Gaussian broadening, ensemble mean±std over snapshots, energy shift, VBM/CBM markers. |

### Examples

```bash
# g(r): compare an ML trajectory against AIMD, all partials
python analysis/gofr.py --input AIMD=aimd/ --input ML=ml/ --cell 10.08 10.08 10.08

# In-O-In corner vs edge angular distribution
python analysis/adf_corner_edge.py --input run=traj.xyz --bridge O --vertex In \
    --cell 10.08 10.08 10.08

# X-ray k*i(k), both methods
python analysis/structure_factor.py --input amorph='cells/*/*.xyz' \
    --method both --cell 10.11 10.11 10.11 --kmax 15

# MSD + diffusion coefficient
python analysis/msd.py --input run=traj.xyz --cell 10.085 10.085 10.085 \
    --dt 0.001 --fit-range 0.2 2.0

# Electronic DOS: three systems overlaid, 25 meV broadening
python analysis/dos.py --input with_OO=oo/dos.dat --input crystal=crys/dos.dat \
    --sigma 0.025 --xlim 5 15
```

## `ml/` — potential training support

### `ml/convert/` — format conversion
Two separate paths by design: the **xyz→extxyz** tools feed QE workflows, the
**LAMMPS** tools handle dump files.

| Tool | What it does |
|---|---|
| `xyz2ext.py` | Walks numbered MD subfolders, converts each `nvt.xyz`→`nvt.extxyz`, stamping `config_type` and the cell. Integer species columns are mapped to elements via the LAMMPS data file's `Masses` (closest standard weight, `ase.data`). |
| `xyz_to_extxyz.py` | Single plain xyz → extxyz, adding a cubic lattice + PBC. |
| `surface_xyz2extxyz.py` | Slab xyz → extxyz, taking the exact box from a LAMMPS `.data` file. |
| `lammps_to_xyz.py` | LAMMPS dump → plain xyz. |
| `surface_lammps2extxyz.py` | LAMMPS dump → extxyz via ASE, preserving velocities. |
| `xyz2lammps.py` | Single xyz → LAMMPS data file, wrapped into `--cell`. |

A LAMMPS dump stores **integer atom types, not elements**, so the two LAMMPS
readers require `--elements` giving the element per type in order; each symbol is
validated against the periodic table:

```bash
python ml/convert/lammps_to_xyz.py melt.lammpstrj melt.xyz --elements In O
```

### `ml/dataset/` — dataset curation

| Tool | What it does |
|---|---|
| `config_add.py` | Stamp a `config_type` onto every frame. |
| `config_remove.py` | Drop frames whose `config_type` matches a list. |
| `count_configs.py` | Count frames per `config_type`. |
| `config_avg.py` | Mean/stdev energy per `config_type` for every energy key found, total and per-atom. |
| `train_split.py` | Train/test split guaranteeing ≥1 of each `config_type` in test; supports test-only types. |

### `ml/mace/` — MACE-specific

| Tool | What it does |
|---|---|
| `energy_parity.py` | Per-atom predicted-vs-reference energy parity with MAE/RMSE/max in meV/atom. Defaults to `MACE_energy` vs `REF_energy`; any keys work via `--pred-key`/`--ref-key`. |
| `plot_ace_descriptors.py` | 2D PCA map + per-species embedding-norm scatter for one selector output, with `config_type` overlays. |
| `plot_descriptors_multi.py` | The same, comparing several selector outputs on a **common** PCA basis (fit on the concatenation), colored by dataset. |

```bash
python ml/mace/energy_parity.py --input validation.extxyz --ref-label DFT --pred-label MACE
```

## Provenance

Each tool was generalized from an existing working script and **regression-checked
against that original** on real data from my papers before being committed. Converters and
dataset utilities reproduce their originals byte-for-byte. Where packaging required a genuine
change (de-hardcoding elements so other peopel can use them, refusing non standard unit cells, removing a
bin-edge rounding artifacts), it is noted in the tool's
documentation. 

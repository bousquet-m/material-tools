# CLAUDE.md — `cli` branch

Guidance for an AI agent working in this repository.

## What this repo is

Tools for building/validating machine-learned interatomic potentials (MLIPs) and
analyzing the trajectories they produce. Every tool was **packaged from an
existing working research script** and regression-checked against that original.

This branch (`cli`) exposes each tool as an **argparse command-line program**.
The `lib` branch has the identical tools as importable functions. The two are
maintained in parallel — a change to one usually needs the same change to the
other.

## Ground rules for changing anything here

1. **Preserve the method.** These scripts encode the author's science. Do not
   "improve" an algorithm, change a default, or swap a numerical approach unless
   explicitly asked. Packaging work means lifting hardcoded values to arguments
   and removing dead code — not redesigning.
2. **Regression-check every change.** The pattern used throughout: run the
   original script (or a verbatim inline reimplementation of its maths) and the
   tool on the same input, then diff. Converters should match **byte-for-byte**;
   numerical tools to floating-point precision. Do not commit a behavioral
   change you have not measured.
3. **Never hardcode a path, an element, or a simulation box.** Inputs come from
   arguments. This is the single most important invariant in the repo.
4. **Flag approximations instead of hiding them.** Every tool has an
   `Assumptions / hardcoded defaults` block in its module docstring. If you add
   or change an approximation (a cutoff, a window, a normalization), say so
   there and in the commit message.
5. **Mirror changes to the `lib` branch** and keep function names/signatures in
   step where practical.

## Environment

Python 3 with `numpy`, `ase`, `matplotlib`; `scipy` additionally for
`analysis/dos.py`. Confirm before running:

```bash
python -c "import numpy, ase, matplotlib; print('ok')"
```

`ase` is the hard dependency — most tools read trajectories through it. For
headless/plot-free runs set `MPLBACKEND=Agg` or pass `--no-plot`.

## The shared interface contract

Nearly every analysis tool follows the same shape:

```bash
python analysis/<tool>.py --input LABEL=PATH [--input LABEL2=PATH2 ...] \
    --cell LX LY LZ [--sample N] [--pattern '*.xyz'] \
    [-o OUT_PREFIX] [--save-fig | --no-plot]
```

- `--input LABEL=PATH` is **repeatable** — that is how you compare datasets
  (e.g. ML vs AIMD) in one invocation. `PATH` may be a file, a glob, or a
  directory. A directory is matched **non-recursively** against `--pattern`
  (default `*.xyz`) — deliberately, so an unrelated trajectory sitting in the
  same folder is not silently averaged in.
- `--cell LX LY LZ` is **required when the frames carry no `Lattice`** (plain
  `.xyz` usually doesn't). There are no fallback boxes; the tool errors instead
  of guessing.
- Output is a whitespace `.dat` per dataset: one `#` header line, numeric
  columns first, so `np.loadtxt(..., usecols=...)` works directly.
- `--save-fig` writes a PNG; `--no-plot` skips the figure entirely.

Always read the tool's `--help` (which prints its full docstring including the
assumptions block) before using it.

## What each tool does — and what it cannot do

### `analysis/gofr.py` — radial distribution g(r)
Every unique partial g_AB(r) plus the number-weighted total. Species auto-detected.
- **Cannot**: find a species that is absent from the *first frame* of each file —
  species detection reads only frame 0, so an element appearing later is missed.
- `--rmax` must be ≤ min(box)/2 or the normalization degrades (not enforced).
- `--taper` is a **cosmetic** cosine blend of g(r)→1 near `r_max`; off by
  default. It hides finite-box tail noise; do not enable it to make a plot look
  nicer and then quote the tail.
- Triclinic cells are fine when they come from the frame's `Lattice`; `--cell`
  itself only expresses an orthorhombic box.

### `analysis/adf_corner_edge.py` — M–X–M corner vs edge angular distribution
Each bridge atom X records the M–X–M angles of its coordinated M pairs, classified
by how many bridge atoms the two M share (1 → corner, ≥2 → edge).
- **Requires `--bridge` and `--vertex` to be different elements** and rejects
  same-species input. Corner/edge sharing is meaningless for one element.
- **Cannot** infer which species is the bridge — you must say.
- Coordination is a **single fixed distance cutoff** (`--angle-cutoff`, default
  2.5 Å), not Voronoi or a smooth coordination function. Face-sharing is lumped
  in with edge.

### `analysis/structure_factor.py` — X-ray interference k·i(k), two ways
`direct` = exact k-space sum over periodic k-vectors from positions;
`ft` = Fourier transform of the partial g(r). `--method both` runs both.
- **Cannot handle elements without Cromer–Mann coefficients.** `CM_PARAMS`
  contains **only In and O** (verified from the source scripts). Any other
  element is a hard error. If you need more, add coefficients **from the
  International Tables for Crystallography** — *never* invent or recall them.
- **X-ray weighting only** — no neutron scattering lengths.
- The `direct` method treats the cell as **orthorhombic** (k = 2πn/L per axis).
- `direct` cost scales roughly as (k_max·L)³ × N_atoms × N_frames; use
  `--sample` on long trajectories or it will run for a very long time.
- Spherical binning offsets bin edges by dk/2 on purpose — degenerate k-shells
  otherwise land on a bin edge and get split by float rounding. Do not "simplify"
  this back.

### `analysis/xray_pdf.py` — real-space X-ray PDF G(r)/T(r), two ways
`rigorous` inverse-FTs k·i(k); `point-atom` is the Z-weighted approximation.
- The point-atom curve **is** the approximation — the whole purpose is comparing
  it against the rigorous one. Do not present it as the reference.
- Inherits every `structure_factor` limit (In/O only, X-ray only).
- The inverse transform is truncated at `--kmax`; the Lorch window (on by
  default) suppresses the resulting ripples at the cost of mild broadening.

### `analysis/msd.py` — mean-squared displacement + diffusion
Per-species ⟨|r(t)−r(0)|²⟩ with minimum-image unwrapping; optional Einstein D.
- **Single time origin** (frame 0), not a windowed/multi-origin average — it is
  noisier at long t. That is intentional, matching the source script.
- Unwrapping **assumes no atom moves more than half a box between consecutive
  frames**. Sparsely-sampled trajectories will silently give wrong MSDs.
- Frames must be in time order; `--dt` is only used when frames carry no time.
- `--fit-range` for D is a **judgement call** — pick the linear diffusive
  regime, not the early ballistic part. There is no automatic regime detection.

### `analysis/density_profile.py` — planar density profile
Per-species mass density (g/cm³) and number density along one axis.
- **Orthorhombic cells only.** A tilted cell is **refused with an error**, not
  approximated — binning a Cartesian axis is ill-defined for a triclinic box.
  (Note `ml/convert/xyz2ext.py` preserves LAMMPS tilt factors, so extxyz from
  that path can legitimately be triclinic.)
- 1D planar profiles only — no radial or cylindrical profiles.

### `analysis/vdos.py` — vibrational DOS
FFT of the position autocorrelation × freq² (equivalent to the velocity
spectrum), Gaussian-smoothed; total and per-species.
- **`--dt` is in ATOMIC UNITS** (1 a.u. = 0.02418885 fs), not fs or ps. This is
  the single easiest mistake to make here; output frequency is cm⁻¹.
- **Uses only one trajectory.** If a multi-file input is given it warns and uses
  the first — VDOS needs one continuous trajectory.
- **Loads every frame into memory**; it cannot stream a very large trajectory.
- Needs no velocities (positions suffice, hence the freq² factor).

### `analysis/dos.py` — electronic DOS
Quantum ESPRESSO `dos.dat`: Gaussian broadening, ensemble mean±std, energy shift,
VBM/CBM markers.
- **Not a trajectory tool** — it reads QE `dos.dat`-style text (energy, dos[, idos]).
  It cannot read other codes' formats, and it does **not** compute a DOS.
- **Not projected/PDOS-aware** — it uses the total-DOS column only.
- Ensemble averaging assumes a shared energy grid; differing grids are linearly
  interpolated onto the first (noted on stderr).
- `--sigma` broadening assumes a **uniform** energy grid.

### `ml/convert/` — format conversion
Two deliberately separate paths: xyz→extxyz for QE workflows, LAMMPS readers for
dump files. Do not merge them.

- `xyz2ext.py` — batch: walks **numbered subfolders**, converting each folder's
  `nvt.xyz`→`nvt.extxyz`, stamping `config_type` = folder name and the cell from
  that folder's LAMMPS data file. **Cannot** work on a single loose file, and
  requires the data file for the cell/elements. Integer species columns are
  mapped via the data file's `Masses` (closest standard weight, `ase.data`).
- `xyz_to_extxyz.py` — single file, adds a **cubic** lattice (`--alat`) only.
- `surface_xyz2extxyz.py` — slab xyz + LAMMPS `.data` box. **Cannot** read data
  files whose `atom_style` ASE doesn't support (e.g. `atomic/kk` fails).
- `lammps_to_xyz.py` — dump → plain xyz, hand-rolled parser. **Assumes the ATOMS
  columns are (id, type, x, y, z) by position**; a different column order is not
  auto-detected.
- `surface_lammps2extxyz.py` — dump → extxyz via ASE, velocities preserved.
- `xyz2lammps.py` — single xyz → LAMMPS data, wrapped into `--cell`.

**A LAMMPS dump stores integer atom types, not elements.** Both LAMMPS readers
therefore **require `--elements`**, giving the element per type in order; each
symbol is validated against the periodic table. There is nothing to "read" from
the file — if you don't know the order, ask; don't guess.

```bash
python ml/convert/lammps_to_xyz.py melt.lammpstrj melt.xyz --elements In O
```

### `ml/dataset/` — dataset curation
`config_add` (stamp a `config_type`), `config_remove` (drop types),
`count_configs` (count per type), `config_avg` (mean/stdev energy per type, total
and per-atom), `train_split` (split guaranteeing ≥1 of each type in test).
- All of these are **`config_type`-driven**. Frames lacking it fall into
  `unknown`/`<none>` and the tools become much less useful — tag first.
- `config_avg` parses comment lines directly (no ASE) and auto-detects any key
  containing "energy".
- `train_split` is reproducible via `--seed`; it does not stratify by anything
  other than `config_type`.

### `ml/mace/` — MACE-specific
- `energy_parity.py` — per-atom predicted-vs-reference energy parity, MAE/RMSE/max
  in meV/atom. Defaults to `MACE_energy` vs `REF_energy` (override with
  `--pred-key`/`--ref-key`, so it works for any potential). **Assumes the two
  energy series are aligned one-to-one** and errors if the counts differ. It
  does **not** do force or stress parity.
- `plot_ace_descriptors.py` / `plot_descriptors_multi.py` — 2D PCA map and
  per-species embedding-norm scatter, for one selector output or several on a
  **common** basis (PCA fit on the concatenation). **Require the selector's
  `.npy` format**: a 1-D object array of dicts (species → 1-D vector). Any other
  descriptor layout is rejected. The paired extxyz is optional and only supplies
  `config_type` labels for overlays.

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
- Scripts in the same directory import each other (`structure_factor` and
  `xray_pdf` use `gofr`). Invoking a script by path works because Python puts the
  script's own directory on `sys.path`; moving a file between directories will
  break those imports.

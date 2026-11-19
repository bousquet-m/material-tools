# mlip-analysis

Tools for building and validating machine-learned interatomic potentials (MLIPs)
and for analyzing the atomistic trajectories they produce.

Everything here was packaged from working research scripts and
**regression-checked against the original** before being committed. The goal was
to make a scattered collection reusable — not to rewrite the science. Each tool
takes its inputs as arguments: no hardcoded paths, no hardcoded elements, no
fallback simulation boxes.

## Pick a branch

The same tools ship behind two interfaces. **`main` holds only this README** —
check out one of these:

| Branch | Interface | Use it when |
|---|---|---|
| **`cli`** | argparse command-line programs | running from a shell or a job script |
| **`lib`** | importable functions | working in a notebook or your own script |

```bash
git checkout cli    # python analysis/gofr.py --input run=traj.xyz --cell 10 10 10
git checkout lib    # from gofr import run; run({"run": "traj.xyz"}, cell=(10,)*3)
```

Both branches carry the identical set of 22 tools and the same layout; each has
its own README with per-tool documentation and examples.

## What's in it

**`analysis/`** — structure, dynamics and spectra, reusable across systems:

- `gofr` — radial distribution g(r), all partials + total
- `adf_corner_edge` — M–X–M angular distribution, corner- vs edge-sharing
- `structure_factor` — X-ray interference k·i(k), direct k-space sum **and** FT of g(r)
- `xray_pdf` — real-space X-ray PDF G(r)/T(r), rigorous vs point-atom approximation
- `msd` — per-species mean-squared displacement + Einstein diffusion coefficient
- `density_profile` — planar per-species mass/number density profile
- `vdos` — vibrational DOS from the position autocorrelation
- `dos` — electronic DOS from Quantum ESPRESSO `dos.dat`, with ensemble averaging

**`ml/`** — potential training support:

- `ml/convert/` — format conversion, kept as two deliberate paths: xyz↔extxyz for
  QE workflows, and LAMMPS dump readers (which require an explicit type→element
  map, since a dump stores integer types, not elements)
- `ml/dataset/` — dataset curation by `config_type`: tagging, filtering, counting,
  energy statistics, train/test splitting
- `ml/mace/` — MACE-specific: per-atom energy parity, and descriptor-embedding
  PCA maps for one or several selector outputs

System-specific one-off scripts and paper-figure generators are deliberately
**not** included.

## Requirements

Python 3, `numpy`, `ase`, `matplotlib`; `scipy` for the electronic DOS tool.

## Conventions

- One script per tool; it computes **and** plots in a single run.
- Numeric output is a whitespace `.dat` with one `#` header and numeric columns
  first, so `np.loadtxt` works directly.
- Several datasets can be overlaid for comparison in a single invocation.
- A cell is taken from the frame's `Lattice` when present, otherwise it must be
  given explicitly.
- Every tool documents its own **assumptions and approximations** in its
  docstring — bond cutoffs, smoothing windows, normalization conventions and the
  like are stated rather than buried.

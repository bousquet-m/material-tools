# mlip-analysis

Tools for building and validating machine-learned interatomic potentials (MLIPs)
and for analyzing the atomistic trajectories they produce.

## Groups

- **`ml/`** — MLIP training/active-learning support: dataset curation, descriptor
  and active-learning diagnostics, format conversion, train/test splitting.
- **`analysis/`** — general, reusable structural and spectroscopic analysis
  (radial distribution g(r), angular distributions, structure factor, density
  profiles, DOS, energy parity, ...). Every tool takes its inputs as arguments —
  no hardcoded paths or system assumptions.

System-specific one-off scripts and paper-figure generators are intentionally
**not** included here.

## Branches

Two parallel interfaces to the same tools:

- **`cli`** — each tool is an argparse command run from the shell, e.g.
  `python analysis/energy_parity.py --input test.extxyz`.
- **`lib`** — each tool exposes importable functions for use in notebooks/scripts.

Pick the branch whose interface you want.

## Conventions

- One script per tool; it computes **and** plots in a single run (`--no-plot`
  suppresses the figure and just writes the data).
- Inputs are passed explicitly; nothing is hardcoded to a machine or a system.
- Species are read from the structure unless a tool needs a fixed pair.

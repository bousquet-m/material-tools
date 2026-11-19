# CLAUDE.md — `main` branch

Guidance for an AI agent working in this repository.

## Read this first: the code is not on this branch

`main` intentionally holds no code — just `README.md`, this file, `.gitignore`,
and empty `analysis/` / `ml/` placeholders left from the initial skeleton. If you
are looking for the tools, you are on the wrong branch — nothing is missing or
broken, and those empty directories are not a failed checkout.

The same 22 tools ship behind two interfaces, on two long-lived parallel
branches:

| Branch | Interface | Check it out when |
|---|---|---|
| `cli` | argparse command-line programs | running from a shell or job script |
| `lib` | importable functions | working in a notebook or your own script |

```bash
git checkout cli   # then read CLAUDE.md on that branch
git checkout lib   # then read CLAUDE.md on that branch
```

**Each branch has its own `CLAUDE.md`** with the full per-tool documentation:
what each tool does, how to invoke it, and — most importantly — what it cannot
do and where it will mislead you. Read the branch's `CLAUDE.md` before using or
modifying anything there.

## What the repo is

Tools for building/validating machine-learned interatomic potentials (MLIPs) and
analyzing the trajectories they produce:

- **`analysis/`** — g(r), corner/edge angular distribution, X-ray structure
  factor k·i(k), X-ray real-space PDF, MSD/diffusion, planar density profile,
  vibrational DOS, electronic DOS.
- **`ml/`** — format converters (xyz↔extxyz for QE, LAMMPS dump readers),
  dataset curation by `config_type`, and MACE-specific energy-parity and
  descriptor-PCA tools.

Everything was **packaged from existing working research scripts** and
regression-checked against those originals.

## Ground rules (they apply on every branch)

1. **Preserve the method.** These tools encode the author's science. Don't
   "improve" an algorithm, change a default, or swap a numerical approach unless
   explicitly asked. Packaging means lifting hardcoded values to arguments and
   removing dead code — not redesigning.
2. **Regression-check every change** against the original behavior and report
   the measured difference. Converters match byte-for-byte; numerical tools to
   floating-point precision.
3. **Never hardcode a path, an element, or a simulation box.**
4. **Flag approximations**, don't hide them — each tool documents its own
   assumptions, cutoffs and normalization conventions.
5. **`cli` and `lib` are parallel.** A change to a tool on one branch almost
   always needs the same change on the other; keep names and signatures in step.

## Two cross-cutting traps worth knowing up front

- **A LAMMPS dump stores integer atom types, not elements.** Every LAMMPS reader
  needs an explicit type→element list. There is nothing to read from the file; if
  you don't know the order, ask rather than guess.
- **Cromer–Mann X-ray form factors are only present for In and O.** The
  structure-factor and X-ray-PDF tools reject other elements by design. If you
  need more, take coefficients from the International Tables for
  Crystallography — never invent or recall them from memory.

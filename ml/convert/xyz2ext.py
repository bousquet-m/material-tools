#!/usr/bin/env python3
"""
xyz2extxyz.py

Walk a directory of numbered MD subfolders, convert each folder's plain
`nvt.xyz` trajectory into an extended-XYZ (`nvt.extxyz`) file, and stamp every
frame with:

  * config_type = the subfolder's name (e.g. "1", "2", ...)
  * the periodic cell + PBC (T T T), read from that folder's LAMMPS data file
    (default: final.data, written by ASE)

The species column of nvt.xyz is auto-detected: if it holds integers they are
treated as LAMMPS atom *types* and mapped to elements using the data file's
`Masses` section; if it holds element symbols they are kept as-is.

Typical use (from the parent that contains folders 1..50):

    python xyz2extxyz.py .

Writes nvt.extxyz into each subfolder that contains an nvt.xyz.
"""

import argparse
import os
import sys

from ase import Atoms
from ase.data import atomic_masses, chemical_symbols
from ase.io import write as ase_write


# --------------------------------------------------------------------------- #
# LAMMPS data-file parsing
# --------------------------------------------------------------------------- #
def mass_to_symbol(mass):
    """Closest element by standard atomic weight (Z = 1..118)."""
    best_z = min(range(1, len(atomic_masses)),
                 key=lambda z: abs(atomic_masses[z] - mass))
    return chemical_symbols[best_z]


def parse_lammps_data(path):
    """
    Return (cell_3x3, type_to_symbol_dict) from a LAMMPS data file.

    Handles orthorhombic boxes and triclinic tilt factors (xy xz yz).
    Positions/cell use a 0-origin; the lo offsets are reported so the caller
    can shift coordinates if the box does not start at 0.
    """
    xlo = xhi = ylo = yhi = zlo = zhi = None
    xy = xz = yz = 0.0
    masses = {}

    with open(path) as fh:
        lines = fh.readlines()

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.split("#")[0].strip()  # strip inline comments
        i += 1
        if not line:
            continue

        low = line.lower()
        if low.endswith("xlo xhi"):
            xlo, xhi = (float(x) for x in line.split()[:2])
        elif low.endswith("ylo yhi"):
            ylo, yhi = (float(x) for x in line.split()[:2])
        elif low.endswith("zlo zhi"):
            zlo, zhi = (float(x) for x in line.split()[:2])
        elif low.endswith("xy xz yz"):
            xy, xz, yz = (float(x) for x in line.split()[:3])
        elif low == "masses":
            # read entries until the next blank line / section header
            while i < len(lines):
                m = lines[i].split("#")[0].strip()
                i += 1
                if not m:
                    break
                toks = m.split()
                # a mass entry is "<int type> <float mass>"; anything else
                # means we've hit the next section header -> stop.
                try:
                    t = int(toks[0])
                    val = float(toks[1])
                except (ValueError, IndexError):
                    i -= 1  # not a mass row; let outer loop re-read it
                    break
                masses[t] = val

    if None in (xlo, xhi, ylo, yhi, zlo, zhi):
        raise ValueError(f"Could not find full box bounds in {path}")

    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    cell = [[lx, 0.0, 0.0],
            [xy, ly, 0.0],
            [xz, yz, lz]]
    lo = (xlo, ylo, zlo)
    type_to_symbol = {t: mass_to_symbol(mval) for t, mval in masses.items()}
    return cell, type_to_symbol, lo


# --------------------------------------------------------------------------- #
# plain-XYZ trajectory reading
# --------------------------------------------------------------------------- #
def read_xyz_frames(path):
    """
    Yield (species_list, positions_list) per frame from a plain XYZ file.
    Each atom line is parsed as: <species> x y z  (extra columns ignored).
    `species` is returned as the raw token (symbol or integer-as-string).
    """
    with open(path) as fh:
        while True:
            header = fh.readline()
            if not header:
                return
            header = header.strip()
            if not header:
                continue
            try:
                natoms = int(header.split()[0])
            except ValueError:
                raise ValueError(f"Bad atom-count line in {path!r}: {header!r}")
            fh.readline()  # comment line
            species, positions = [], []
            for _ in range(natoms):
                toks = fh.readline().split()
                if len(toks) < 4:
                    raise ValueError(f"Truncated atom line in {path!r}")
                species.append(toks[0])
                positions.append([float(toks[1]), float(toks[2]), float(toks[3])])
            yield species, positions


def resolve_symbols(species_tokens, type_to_symbol):
    """Map a frame's species tokens to element symbols."""
    out = []
    for tok in species_tokens:
        try:
            t = int(tok)
        except ValueError:
            out.append(tok)            # already an element symbol
            continue
        if t not in type_to_symbol:
            raise KeyError(
                f"Atom type {t} in xyz not found in data-file Masses "
                f"(have types {sorted(type_to_symbol)})")
        out.append(type_to_symbol[t])
    return out


# --------------------------------------------------------------------------- #
# per-folder conversion
# --------------------------------------------------------------------------- #
def convert_folder(folder, data_name, in_name, out_name, config_type):
    data_path = os.path.join(folder, data_name)
    in_path = os.path.join(folder, in_name)
    out_path = os.path.join(folder, out_name)

    cell, type_to_symbol, lo = parse_lammps_data(data_path)
    shift = any(abs(v) > 1e-9 for v in lo)

    images = []
    for species_tokens, positions in read_xyz_frames(in_path):
        symbols = resolve_symbols(species_tokens, type_to_symbol)
        atoms = Atoms(symbols=symbols, positions=positions,
                      cell=cell, pbc=True)
        if shift:
            atoms.positions -= lo  # move to a 0-origin cell
        atoms.info["config_type"] = config_type
        images.append(atoms)

    if not images:
        raise ValueError(f"No frames read from {in_path}")

    ase_write(out_path, images, format="extxyz")
    return out_path, len(images), images[0].get_chemical_formula()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Convert per-folder nvt.xyz trajectories to extxyz with "
                    "config_type and PBC.")
    p.add_argument("root", nargs="?", default=".",
                   help="Parent directory holding the numbered subfolders "
                        "(default: current directory).")
    p.add_argument("--data", default="final.data",
                   help="LAMMPS data file in each folder used for cell + "
                        "element masses (default: final.data).")
    p.add_argument("--input", default="nvt.xyz",
                   help="Input plain-XYZ filename (default: nvt.xyz).")
    p.add_argument("--output", default="nvt.extxyz",
                   help="Output extended-XYZ filename (default: nvt.extxyz).")
    p.add_argument("--digits-only", action="store_true",
                   help="Only process subfolders whose name is all digits.")
    p.add_argument("-n", "--dry-run", action="store_true",
                   help="List what would be done without writing files.")
    args = p.parse_args(argv)

    root = args.root
    if not os.path.isdir(root):
        p.error(f"root is not a directory: {root}")

    subdirs = sorted(
        (d for d in os.listdir(root)
         if os.path.isdir(os.path.join(root, d))),
        key=lambda d: (not d.isdigit(), int(d) if d.isdigit() else 0, d))

    n_ok = n_skip = n_err = 0
    for d in subdirs:
        if args.digits_only and not d.isdigit():
            continue
        folder = os.path.join(root, d)
        in_path = os.path.join(folder, args.input)
        if not os.path.isfile(in_path):
            continue  # not a run folder; silently skip
        data_path = os.path.join(folder, args.data)
        if not os.path.isfile(data_path):
            print(f"[skip] {d}: no {args.data}", file=sys.stderr)
            n_skip += 1
            continue

        if args.dry_run:
            print(f"[dry-run] {d}: would write {args.output} "
                  f"(config_type={d})")
            n_ok += 1
            continue

        try:
            out_path, nframes, formula = convert_folder(
                folder, args.data, args.input, args.output, config_type=d)
        except Exception as exc:  # keep going across folders
            print(f"[error] {d}: {exc}", file=sys.stderr)
            n_err += 1
            continue
        print(f"[ok] {d}: {nframes} frames, {formula} -> {out_path} "
              f"(config_type={d})")
        n_ok += 1

    print(f"\nDone. {n_ok} converted, {n_skip} skipped, {n_err} errors.",
          file=sys.stderr)
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())

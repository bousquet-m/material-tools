#!/usr/bin/env python3
"""
Convert per-folder plain nvt.xyz MD trajectories to extended-XYZ, stamping each
frame with config_type = the subfolder name and the periodic cell + PBC read
from that folder's LAMMPS data file. Importable-function interface.

    from xyz2ext import convert_folder, convert_tree, parse_lammps_data
    convert_tree(".", data="final.data", input="nvt.xyz", output="nvt.extxyz")

The xyz species column is auto-detected: integer tokens are treated as LAMMPS
atom types and mapped to elements via the data file's Masses section (closest
standard atomic weight, ase.data); element symbols are kept as-is. No element is
hardcoded.
"""
import os
import sys

from ase import Atoms
from ase.data import atomic_masses, chemical_symbols
from ase.io import write as ase_write


def mass_to_symbol(mass):
    """Closest element by standard atomic weight (Z = 1..118)."""
    best_z = min(range(1, len(atomic_masses)),
                 key=lambda z: abs(atomic_masses[z] - mass))
    return chemical_symbols[best_z]


def parse_lammps_data(path):
    """Return (cell_3x3, type_to_symbol, lo) from a LAMMPS data file."""
    xlo = xhi = ylo = yhi = zlo = zhi = None
    xy = xz = yz = 0.0
    masses = {}
    with open(path) as fh:
        lines = fh.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].split("#")[0].strip()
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
            while i < len(lines):
                m = lines[i].split("#")[0].strip()
                i += 1
                if not m:
                    break
                toks = m.split()
                try:
                    t = int(toks[0]); val = float(toks[1])
                except (ValueError, IndexError):
                    i -= 1
                    break
                masses[t] = val
    if None in (xlo, xhi, ylo, yhi, zlo, zhi):
        raise ValueError(f"Could not find full box bounds in {path}")
    lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
    cell = [[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]]
    return cell, {t: mass_to_symbol(mval) for t, mval in masses.items()}, (xlo, ylo, zlo)


def read_xyz_frames(path):
    """Yield (species_tokens, positions) per frame from a plain XYZ file."""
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
            fh.readline()
            species, positions = [], []
            for _ in range(natoms):
                toks = fh.readline().split()
                if len(toks) < 4:
                    raise ValueError(f"Truncated atom line in {path!r}")
                species.append(toks[0])
                positions.append([float(toks[1]), float(toks[2]), float(toks[3])])
            yield species, positions


def resolve_symbols(species_tokens, type_to_symbol):
    """Map a frame's species tokens (symbols or integer types) to element symbols."""
    out = []
    for tok in species_tokens:
        try:
            t = int(tok)
        except ValueError:
            out.append(tok)
            continue
        if t not in type_to_symbol:
            raise KeyError(f"Atom type {t} not in data-file Masses "
                           f"(have {sorted(type_to_symbol)})")
        out.append(type_to_symbol[t])
    return out


def convert_folder(folder, data_name, in_name, out_name, config_type):
    """Convert one folder's plain xyz -> extxyz with config_type and PBC."""
    cell, type_to_symbol, lo = parse_lammps_data(os.path.join(folder, data_name))
    shift = any(abs(v) > 1e-9 for v in lo)
    images = []
    for species_tokens, positions in read_xyz_frames(os.path.join(folder, in_name)):
        atoms = Atoms(symbols=resolve_symbols(species_tokens, type_to_symbol),
                      positions=positions, cell=cell, pbc=True)
        if shift:
            atoms.positions -= lo
        atoms.info["config_type"] = config_type
        images.append(atoms)
    if not images:
        raise ValueError(f"No frames read from {os.path.join(folder, in_name)}")
    out_path = os.path.join(folder, out_name)
    ase_write(out_path, images, format="extxyz")
    return out_path, len(images), images[0].get_chemical_formula()


def convert_tree(root=".", data="final.data", input="nvt.xyz", output="nvt.extxyz",
                 digits_only=False):
    """Walk numbered subfolders of `root` and convert each. Returns a summary dict."""
    subdirs = sorted((d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))),
                     key=lambda d: (not d.isdigit(), int(d) if d.isdigit() else 0, d))
    ok, skip, err = [], [], []
    for d in subdirs:
        if digits_only and not d.isdigit():
            continue
        folder = os.path.join(root, d)
        if not os.path.isfile(os.path.join(folder, input)):
            continue
        if not os.path.isfile(os.path.join(folder, data)):
            skip.append(d)
            continue
        try:
            convert_folder(folder, data, input, output, config_type=d)
            ok.append(d)
        except Exception as exc:
            print(f"[error] {d}: {exc}", file=sys.stderr)
            err.append(d)
    return {"converted": ok, "skipped": skip, "errors": err}

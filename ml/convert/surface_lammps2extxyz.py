#!/usr/bin/env python3
"""
surface_lammps2extxyz.py -- convert a LAMMPS dump trajectory to extxyz via ASE,
preserving velocities and enforcing 3D PBC.

Packaged from surface_lammps2extxyz.py; the hardcoded specorder=['In','O'] is
replaced by a required --elements list (type order), validated against ase.data.
A LAMMPS dump stores integer atom types, so this mapping must be given.

    surface_lammps2extxyz.py production.lammpstrj -o production.extxyz --elements In O
"""
import argparse
import os

from ase.data import chemical_symbols
from ase.io import read, write


def convert_traj_to_extxyz(traj_path, output_path, elements):
    """Convert a LAMMPS dump to extxyz. `elements` is the type order (specorder)."""
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Could not find trajectory file: '{traj_path}'")
    try:
        traj = read(traj_path, format="lammps-dump-text", index=":", specorder=elements)
    except Exception as e:
        print(f"specorder read failed, falling back to type->element by Z order: {e}")
        traj = read(traj_path, format="lammps-dump-text", index=":")
        zmap = {i + 1: el for i, el in enumerate(elements)}
        for atoms in traj:
            atoms.set_chemical_symbols([zmap[z] for z in atoms.get_atomic_numbers()])
    for atoms in traj:
        atoms.set_pbc([True, True, True])
    if "velocities" in traj[0].arrays:
        print("-> Found velocity data; preserving inside extxyz.")
    write(output_path, traj, format="extxyz")
    return len(traj)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input .lammpstrj file")
    p.add_argument("-o", "--output", default=None,
                   help="output .extxyz (default: <input stem>.extxyz)")
    p.add_argument("--elements", nargs="+", required=True, metavar="EL",
                   help="element per LAMMPS type, in order (type 1 first), e.g. In O")
    args = p.parse_args(argv)

    bad = [el for el in args.elements if el not in chemical_symbols]
    if bad:
        p.error(f"not valid element symbol(s): {bad}")
    out = args.output or args.input.rsplit(".", 1)[0] + ".extxyz"
    n = convert_traj_to_extxyz(args.input, out, args.elements)
    print(f"Wrote {n} frames to {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
xyz2lammps.py -- convert a single .xyz structure to a LAMMPS data file, setting
the cell and wrapping atoms into it.

Packaged from xyz2lammps.py: the hardcoded filename/cell became CLI arguments;
elements are read from the .xyz (ASE), nothing hardcoded.

    xyz2lammps.py final_last.xyz --cell 20.25182 20.25182 20.25182 -o lammps.data
"""
import argparse

from ase.io import read, write


def convert_xyz_to_lammps(input_file, output_file, cell):
    """Read an xyz, set a (cubic/orthorhombic) cell, wrap, write a LAMMPS data file."""
    atoms = read(input_file)
    if isinstance(atoms, list):
        atoms = atoms[-1]
    atoms.set_cell(cell)
    atoms.set_pbc([True, True, True])
    atoms.wrap()
    write(output_file, atoms, format="lammps-data")
    return output_file


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input .xyz")
    p.add_argument("--cell", type=float, nargs=3, required=True, metavar=("LX", "LY", "LZ"),
                   help="orthorhombic box lengths (Å)")
    p.add_argument("-o", "--output", default="lammps.data", help="output LAMMPS data file")
    args = p.parse_args(argv)
    convert_xyz_to_lammps(args.input, args.output, args.cell)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

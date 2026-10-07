#!/usr/bin/env python3
"""
xyz2lammps.py -- single .xyz structure -> LAMMPS data file. Importable function.

    from xyz2lammps import convert_xyz_to_lammps
    convert_xyz_to_lammps("final_last.xyz", "lammps.data", (20.25182,)*3)

Elements are read from the .xyz (ASE); the cell is given.
"""
from ase.io import read, write


def convert_xyz_to_lammps(input_file, output_file, cell):
    """Read an xyz, set the cell, wrap, write a LAMMPS data file."""
    atoms = read(input_file)
    if isinstance(atoms, list):
        atoms = atoms[-1]
    atoms.set_cell(cell)
    atoms.set_pbc([True, True, True])
    atoms.wrap()
    write(output_file, atoms, format="lammps-data")
    return output_file

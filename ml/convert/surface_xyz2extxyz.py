#!/usr/bin/env python3
"""
Convert a slab .xyz to extxyz, taking the exact cell from a LAMMPS .data file.
Elements are read from the .xyz. Importable-function interface.

    from surface_xyz2extxyz import convert_slab_to_extxyz
    convert_slab_to_extxyz("slab_final.xyz", "slab_final.data", "slab_final.extxyz")
"""
import os

from ase.io import read, write


def convert_slab_to_extxyz(xyz_path="slab_final.xyz", data_path="slab_final.data",
                           output_path="slab_final.extxyz"):
    if not os.path.exists(xyz_path) or not os.path.exists(data_path):
        raise FileNotFoundError(f"Make sure both '{xyz_path}' and '{data_path}' exist.")
    atoms = read(xyz_path)
    if isinstance(atoms, list):
        atoms = atoms[0]
    ref_box = read(data_path, format="lammps-data")
    atoms.set_cell(ref_box.get_cell())
    atoms.set_pbc([True, True, True])
    write(output_path, atoms, format="extxyz")
    return output_path

#!/usr/bin/env python3
"""
surface_lammps2extxyz.py -- LAMMPS dump -> extxyz via ASE (velocities preserved,
3D PBC enforced). Importable function.

    from surface_lammps2extxyz import convert_traj_to_extxyz
    convert_traj_to_extxyz("production.lammpstrj", "production.extxyz", ["In", "O"])

`elements` is the LAMMPS type order (specorder); a dump stores integer types.
"""
import os

from ase.io import read, write


def convert_traj_to_extxyz(traj_path, output_path, elements):
    """Convert a LAMMPS dump to extxyz. `elements` is the type order (specorder)."""
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Could not find trajectory file: '{traj_path}'")
    try:
        traj = read(traj_path, format="lammps-dump-text", index=":", specorder=elements)
    except Exception:
        traj = read(traj_path, format="lammps-dump-text", index=":")
        zmap = {i + 1: el for i, el in enumerate(elements)}
        for atoms in traj:
            atoms.set_chemical_symbols([zmap[z] for z in atoms.get_atomic_numbers()])
    for atoms in traj:
        atoms.set_pbc([True, True, True])
    write(output_path, traj, format="extxyz")
    return len(traj)

#!/usr/bin/env python3
import os
from ase.io import read, write

def convert_slab_to_extxyz(xyz_path='slab_final.xyz', data_path='slab_final.data', output_path='slab_final.extxyz'):
    if not os.path.exists(xyz_path) or not os.path.exists(data_path):
        raise FileNotFoundError(f"Make sure both '{xyz_path}' and '{data_path}' exist in this directory.")
    
    print(f"Reading coordinates and elements from: {xyz_path}")
    atoms = read(xyz_path)
    if isinstance(atoms, list):
        atoms = atoms[0]  # Ensure we have a single Atoms object
        
    print(f"Reading exact simulation box from: {data_path}")
    ref_box = read(data_path, format='lammps-data')
    
    # Transfer the cell vectors and force 3D periodic boundary conditions (p p p)
    atoms.set_cell(ref_box.get_cell())
    atoms.set_pbc([True, True, True])
    
    print(f"Writing extended XYZ to: {output_path}")
    write(output_path, atoms, format='extxyz')
    print("Conversion completed successfully!\n")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Convert a slab .xyz to extxyz, taking the cell from a "
                    "LAMMPS .data file (elements read from the .xyz).")
    p.add_argument("xyz", help="input slab .xyz (carries element symbols)")
    p.add_argument("data", help="LAMMPS .data file providing the exact box")
    p.add_argument("-o", "--output", default=None,
                   help="output .extxyz (default: <xyz stem>.extxyz)")
    args = p.parse_args()
    out = args.output or args.xyz.rsplit(".", 1)[0] + ".extxyz"
    convert_slab_to_extxyz(args.xyz, args.data, out)

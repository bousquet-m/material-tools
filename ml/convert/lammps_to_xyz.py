#!/usr/bin/env python3
"""
lammps_to_xyz.py -- LAMMPS dump (.lammpstrj) -> plain .xyz. Importable function.

    from lammps_to_xyz import convert_lammpstrj_to_xyz
    convert_lammpstrj_to_xyz("melt.lammpstrj", "melt.xyz", ["In", "O"])

`elements[i]` is the symbol for LAMMPS type i+1 (a dump stores integer types, so
the mapping must be given). Parser kept from custom_lammps_to_dump_cmd.py; the
ATOMS columns are read as (id, type, x, y, z) by position.
"""


def convert_lammpstrj_to_xyz(input_file, output_file, elements):
    """Convert a LAMMPS dump to plain xyz. `elements[i]` is the symbol for type i+1."""
    type_mapping = {i + 1: el for i, el in enumerate(elements)}
    with open(input_file, "r") as infile, open(output_file, "w") as outfile:
        timestep = None
        atom_count = 0
        atom_data = []
        for line in infile:
            line = line.strip()
            if line.startswith("ITEM: TIMESTEP"):
                timestep = int(infile.readline().strip())
            elif line.startswith("ITEM: NUMBER OF ATOMS"):
                atom_count = int(infile.readline().strip())
            elif line.startswith("ITEM: ATOMS"):
                continue
            elif line == "":
                continue
            else:
                try:
                    info = line.split()
                    atom_type = int(info[1])
                    x, y, z = map(float, info[2:5])
                    symbol = type_mapping.get(atom_type, "Unknown")
                    atom_data.append(f"{symbol} {x:.6f} {y:.6f} {z:.6f}")
                    if len(atom_data) == atom_count:
                        outfile.write(f"{atom_count}\n")
                        outfile.write(f"timestep: {timestep}\n")
                        for atom in atom_data:
                            outfile.write(f"{atom}\n")
                        atom_data = []
                except (ValueError, IndexError):
                    continue
    return output_file

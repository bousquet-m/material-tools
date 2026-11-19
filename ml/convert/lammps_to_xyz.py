#!/usr/bin/env python3
"""
lammps_to_xyz.py -- convert a LAMMPS dump (.lammpstrj) to a plain .xyz trajectory.

Packaged from custom_lammps_to_dump_cmd.py; the manual dump parser is kept as-is,
except the hardcoded {1:In, 2:O} type map is replaced by a required --elements
list (type 1 -> elements[0], type 2 -> elements[1], ...), each validated against
the periodic table (ase.data). A LAMMPS dump stores integer atom types, not
elements, so this mapping must be given -- there is nothing to read from the file.

    lammps_to_xyz.py melt.lammpstrj melt.xyz --elements In O

Assumptions / hardcoded defaults:
  - the dump ATOMS columns are parsed as (id, type, x, y, z) by position
    (fields 2-5), matching the source script; dumps with a different column
    order are not auto-detected.
"""
import argparse
import os

from ase.data import chemical_symbols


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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input .lammpstrj file")
    p.add_argument("output", help="output .xyz file")
    p.add_argument("--elements", nargs="+", required=True, metavar="EL",
                   help="element per LAMMPS type, in order (type 1 first), e.g. In O")
    args = p.parse_args(argv)

    bad = [el for el in args.elements if el not in chemical_symbols]
    if bad:
        p.error(f"not valid element symbol(s): {bad}")
    if not os.path.exists(args.input):
        p.error(f"input not found: {args.input}")

    convert_lammpstrj_to_xyz(args.input, args.output, args.elements)
    print(f"Conversion complete! Output saved to: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()

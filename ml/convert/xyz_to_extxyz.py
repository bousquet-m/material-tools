#!/usr/bin/env python3
"""
Convert a standard XYZ trajectory file to extended XYZ (extxyz) format
by adding periodic boundary conditions and cubic lattice information.
"""

import sys
import argparse


def convert_xyz_to_extxyz(input_file, output_file, alat):
    """Convert XYZ to extXYZ, adding Lattice and PBC to the comment line."""
    lattice_str = (
        f'Lattice="{alat:.6f} 0.000000 0.000000 '
        f'0.000000 {alat:.6f} 0.000000 '
        f'0.000000 0.000000 {alat:.6f}"'
    )
    pbc_str = 'pbc="T T T"'

    with open(input_file, "r") as fin, open(output_file, "w") as fout:
        frame = 0
        while True:
            # Read number of atoms
            natoms_line = fin.readline()
            if not natoms_line:
                break  # EOF

            natoms_line = natoms_line.strip()
            if not natoms_line:
                continue  # skip blank lines between frames

            try:
                natoms = int(natoms_line)
            except ValueError:
                print(f"Warning: unexpected line (expected atom count): '{natoms_line}'", file=sys.stderr)
                continue

            # Read comment line
            comment = fin.readline().strip()

            # Build new extxyz comment line
            # Preserve any existing comment content after the lattice/pbc info
            properties_str = 'Properties=species:S:1:pos:R:3'
            if comment:
                new_comment = f'{lattice_str} {pbc_str} {properties_str} comment="{comment}"'
            else:
                new_comment = f'{lattice_str} {pbc_str} {properties_str}'

            # Write header
            fout.write(f"{natoms}\n")
            fout.write(f"{new_comment}\n")

            # Read and write atom lines
            for i in range(natoms):
                atom_line = fin.readline()
                if not atom_line:
                    print(f"Error: unexpected EOF in frame {frame}, atom {i}", file=sys.stderr)
                    sys.exit(1)
                fout.write(atom_line)

            frame += 1

    print(f"Converted {frame} frame(s): {input_file} -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert XYZ trajectory to extXYZ format")
    parser.add_argument("input", help="Input .xyz file")
    parser.add_argument("-o", "--output", help="Output .extxyz file (default: input with .extxyz extension)")
    parser.add_argument("-a", "--alat", type=float, default=20.25, help="Lattice constant (default: 20.25)")
    args = parser.parse_args()

    if args.output is None:
        args.output = args.input.rsplit(".", 1)[0] + ".extxyz"

    convert_xyz_to_extxyz(args.input, args.output, args.alat)

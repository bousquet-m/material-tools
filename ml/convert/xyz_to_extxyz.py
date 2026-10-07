#!/usr/bin/env python3
"""
Convert a standard XYZ trajectory to extended XYZ (adds a cubic Lattice + PBC to
each frame's comment line). Importable-function interface.

    from xyz_to_extxyz import convert_xyz_to_extxyz
    convert_xyz_to_extxyz("in.xyz", "out.extxyz", alat=20.25)

Elements are copied verbatim from the input; only the lattice constant is a
parameter (cubic box).
"""
import sys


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
            natoms_line = fin.readline()
            if not natoms_line:
                break
            natoms_line = natoms_line.strip()
            if not natoms_line:
                continue
            try:
                natoms = int(natoms_line)
            except ValueError:
                print(f"Warning: unexpected line (expected atom count): '{natoms_line}'",
                      file=sys.stderr)
                continue

            comment = fin.readline().strip()
            properties_str = 'Properties=species:S:1:pos:R:3'
            if comment:
                new_comment = f'{lattice_str} {pbc_str} {properties_str} comment="{comment}"'
            else:
                new_comment = f'{lattice_str} {pbc_str} {properties_str}'

            fout.write(f"{natoms}\n")
            fout.write(f"{new_comment}\n")
            for i in range(natoms):
                atom_line = fin.readline()
                if not atom_line:
                    raise EOFError(f"unexpected EOF in frame {frame}, atom {i}")
                fout.write(atom_line)
            frame += 1
    return frame

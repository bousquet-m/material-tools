#!/usr/bin/env python3
"""Remove frames whose config_type is in a given list. Importable function.

    from config_remove import remove_config_types
    kept = remove_config_types("in.extxyz", "out.extxyz", ["cool", "highT"])
"""
from ase.io import read, write


def remove_config_types(input_file, output_file, remove, key="config_type"):
    """Write only the frames whose `key` value is not in `remove`. Returns kept count."""
    atoms = read(input_file, index=":")
    filtered = [at for at in atoms if at.info.get(key) not in remove]
    write(output_file, filtered)
    return len(filtered)

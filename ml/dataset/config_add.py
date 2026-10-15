#!/usr/bin/env python3
"""Stamp a config_type onto every frame of an extxyz. Importable function.

    from config_add import add_config_type
    add_config_type("in.extxyz", "out.extxyz", "generated")
"""
from ase.io import read, write


def add_config_type(input_file, output_file, config_type):
    """Read all frames, set atoms.info['config_type']=config_type, write them out."""
    frames = read(input_file, index=":")
    for atoms in frames:
        atoms.info["config_type"] = config_type
    write(output_file, frames)
    return output_file

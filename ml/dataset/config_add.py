from ase.io import read, write
import argparse

def add_config_type(input_file, output_file, config_type):
    # Read all frames from input .extxyz file
    frames = read(input_file, index=':')
    
    for i, atoms in enumerate(frames):
        atoms.info["config_type"] = config_type  # Assign tag
    
    # Write modified frames to new .extxyz
    write(output_file, frames)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add config_type to extxyz file.")
    parser.add_argument("--input", required=True, help="Input .extxyz file")
    parser.add_argument("--output", required=True, help="Output .extxyz file with config_type")
    parser.add_argument("--config_type", required=True, help="Value to assign to config_type (e.g., 'generated')")
    args = parser.parse_args()
    
    add_config_type(args.input, args.output, args.config_type)


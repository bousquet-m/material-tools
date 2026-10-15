import argparse
from ase.io import read, write

def main():
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(description="Filter ASE atoms objects based on config_type.")
    
    # Required positional arguments
    parser.add_argument("input", help="Path to the input file (e.g., a.extxyz)")
    parser.add_argument("output", help="Path to the output file (e.g., filtered.extxyz)")
    
    # Optional argument for values to remove (accepts one or more strings)
    parser.add_argument("-r", "--remove", nargs="+", required=True,
                        help="The config_type value(s) to remove. Provide as a space-separated list.")

    args = parser.parse_args()

    key_to_check = "config_type"
    
    print(f"Reading {args.input}...")
    try:
        atoms = read(args.input, index=":")
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Filtering logic
    # Using 'not in' allows args.remove to be a single string or a list
    filtered_atoms = [at for at in atoms if at.info.get(key_to_check) not in args.remove]

    # Write the output
    write(args.output, filtered_atoms)
    print(f"Removed configurations matching: {args.remove}")
    print(f"Saved {len(filtered_atoms)} items to {args.output}")

if __name__ == "__main__":
    main()

import argparse
import random
from ase.io import read, write
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(
        description="Split ASE atoms objects into 90/10 train/test sets, "
                    "ensuring at least one of each config_type in the test set."
    )
    parser.add_argument("input", help="Path to the input file (e.g., a.extxyz)")
    parser.add_argument("train_output", help="Path to the training output file (90%%)")
    parser.add_argument("test_output", help="Path to the test output file (10%%)")
    parser.add_argument("-s", "--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("-f", "--fraction", type=float, default=0.1,
                        help="Fraction for the test set (default: 0.1)")
    parser.add_argument("--test-only", nargs="+", default=[],
                        help="config_type value(s) that go ONLY into the test set (excluded from train)")

    args = parser.parse_args()
    random.seed(args.seed)

    key = "config_type"

    print(f"Reading {args.input}...")
    try:
        atoms = read(args.input, index=":")
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Separate out configs that must go exclusively into test
    exclusive_test = []
    remaining = []
    for at in atoms:
        ct = at.info.get(key, "unknown")
        if ct in args.test_only:
            exclusive_test.append(at)
        else:
            remaining.append(at)

    if exclusive_test:
        print(f"Set aside {len(exclusive_test)} configs with --test-only types: {args.test_only}")

    # Group remaining by config_type
    by_type = defaultdict(list)
    for at in remaining:
        ct = at.info.get(key, "unknown")
        by_type[ct].append(at)

    train = []
    test = []

    # For each config_type, guarantee at least one in test, then split the rest
    for ct, group in by_type.items():
        random.shuffle(group)
        # Reserve one for test
        test.append(group[0])
        rest = group[1:]

        if rest:
            n_test = max(0, round(len(group) * args.fraction) - 1)  # -1 because we already took one
            test.extend(rest[:n_test])
            train.extend(rest[n_test:])

    # Add exclusive test-only configs
    test.extend(exclusive_test)

    # Shuffle both sets
    random.shuffle(train)
    random.shuffle(test)

    # Summary by config_type
    print(f"\n{'config_type':<30} {'train':>8} {'test':>8} {'total':>8}")
    print("-" * 58)
    all_types = sorted(set(at.info.get(key, "unknown") for at in atoms))
    for ct in all_types:
        n_train = sum(1 for at in train if at.info.get(key, "unknown") == ct)
        n_test = sum(1 for at in test if at.info.get(key, "unknown") == ct)
        label = f"{ct} (test-only)" if ct in args.test_only else ct
        print(f"{label:<30} {n_train:>8} {n_test:>8} {n_train + n_test:>8}")
    print("-" * 58)
    print(f"{'TOTAL':<30} {len(train):>8} {len(test):>8} {len(train) + len(test):>8}")

    write(args.train_output, train)
    write(args.test_output, test)
    print(f"\nSaved {len(train)} to {args.train_output}")
    print(f"Saved {len(test)} to {args.test_output}")


if __name__ == "__main__":
    main()

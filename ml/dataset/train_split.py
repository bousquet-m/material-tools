#!/usr/bin/env python3
"""Split frames into train/test, guaranteeing >=1 of each config_type in test.
Importable functions.

    from train_split import split_train_test
    train, test = split_train_test(atoms, fraction=0.1, seed=42, test_only=["cool"])

Logic kept from train_split.py: per config_type, reserve one frame for test then
split the rest by `fraction`; `test_only` types go exclusively to test.
"""
import random
from collections import defaultdict

from ase.io import read, write


def split_train_test(atoms, fraction=0.1, seed=42, test_only=(), key="config_type"):
    """Return (train, test) lists. `atoms` is a list of Atoms."""
    rng = random.Random(seed)
    exclusive_test, remaining = [], []
    for at in atoms:
        (exclusive_test if at.info.get(key, "unknown") in test_only else remaining).append(at)

    by_type = defaultdict(list)
    for at in remaining:
        by_type[at.info.get(key, "unknown")].append(at)

    train, test = [], []
    for ct, group in by_type.items():
        rng.shuffle(group)
        test.append(group[0])
        rest = group[1:]
        if rest:
            n_test = max(0, round(len(group) * fraction) - 1)
            test.extend(rest[:n_test])
            train.extend(rest[n_test:])
    test.extend(exclusive_test)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def split_file(input_file, train_output, test_output, fraction=0.1, seed=42, test_only=()):
    """Read an extxyz, split, and write train/test files. Returns (n_train, n_test)."""
    atoms = read(input_file, index=":")
    train, test = split_train_test(atoms, fraction, seed, test_only)
    write(train_output, train)
    write(test_output, test)
    return len(train), len(test)

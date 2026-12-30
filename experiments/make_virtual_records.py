"""Virtual records for the training of the set network: 34 files with 480 records each. Files 32 and 33 are for monitoring only.

Usage: python -m experiments.make_virtual_records [first file] [last file + 1]
Writes cache/virtual/records_XX.pt and, with 10 % of the error sizes, cache/virtual/small_errors_XX.pt.
"""
import sys

import torch

from puffsplat.paths import CACHE
from puffsplat.set_network import make_file

if __name__ == "__main__":
    torch.set_num_threads(1)
    first, last = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 34)
    folder = CACHE / "virtual"
    folder.mkdir(exist_ok=True)
    for i in range(first, last):
        for name, seed, small in (("records", 5000, False), ("small_errors", 9000, True)):
            path = folder / f"{name}_{i:02d}.pt"
            if not path.exists() and not (small and i >= 32):
                make_file(path, seed + i, small_errors=small)
                print(path.name, flush=True)

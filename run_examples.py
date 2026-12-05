"""Predict ks/krms and the intermediate DRM quantities from height maps."""
import argparse
from pathlib import Path

import numba
import numpy as np

from drm import calculate_ks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", nargs="*", type=Path, help="NPZ files with height, x and y arrays")
    args = parser.parse_args()
    examples = Path(__file__).resolve().parent / "examples"
    maps = args.maps or [examples / "Yang-2023-3611.npz", examples / "Thakkar-2017-Grit.npz"]
    numba.set_num_threads(min(8, numba.get_num_threads()))

    for path in maps:
        with np.load(path, allow_pickle=False) as grid:
            dx = float(np.median(np.diff(grid["x"])))
            dy = float(np.median(np.diff(grid["y"])))
            result = calculate_ks(grid["height"], dx, dy)

        print(f"{path.stem}: ks/krms = {result['ks_over_krms']:.12g}")
        for key in ("krms", "Lx", "Ly", "M0", "M", "dM_over_krms", "H95_over_krms", "kM_over_krms"):
            value = result[key]
            display = "spanwise invariant" if value is None else f"{value:.12g}"
            print(f"  {key.replace('_over_', '/')} = {display}")


if __name__ == "__main__":
    main()

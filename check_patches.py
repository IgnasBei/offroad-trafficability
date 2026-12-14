"""Find damaged .npz files (patches and terrain) and move them out of the data folder.

A file can be damaged when the data folder is copied. np.load only
checks a file when an array is read, so a damaged file crashes training at a random moment.
This reads every array of every file once. dataset.py leaves out patches whose files are gone.

    python check_patches.py --data data_dk            # list damaged files
    python check_patches.py --data data_dk --move     # and move them to data_dk/damaged/
"""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def damaged(path: Path):
    try:
        with np.load(path) as saved:
            for name in saved.files:
                saved[name]
        return None
    except Exception as error:  # noqa: BLE001 - any read failure means the file is unusable
        return f"{type(error).__name__}: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data_dk")
    parser.add_argument("--move", action="store_true", help="Move damaged files to <data>/damaged/")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    data = Path(args.data)
    paths = sorted((data / "patches").glob("*.npz")) + sorted((data / "terrain").glob("*.npz"))
    print(f"Checking {len(paths)} files", flush=True)
    bad = []
    with ThreadPoolExecutor(args.workers) as pool:
        for number, (path, error) in enumerate(zip(paths, pool.map(damaged, paths)), 1):
            if error:
                bad.append(path)
                print(f"DAMAGED {path}: {error}", flush=True)
            if number % 20000 == 0:
                print(f"{number}/{len(paths)} checked, {len(bad)} damaged", flush=True)

    if args.move and bad:
        for path in bad:
            target = data / "damaged" / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
    print(f"Done: {len(bad)} damaged of {len(paths)}" + (", moved to " + str(data / "damaged") if args.move and bad else ""))


if __name__ == "__main__":
    main()

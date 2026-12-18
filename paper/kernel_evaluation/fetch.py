"""Downloads the PDB chains of the kernel evaluation and stores their frames.

    python paper/kernel_evaluation/fetch.py [--data DIR]

Reads paper/data/evaluation_chains.csv (the 529 evaluation chains, in pool order) and paper/data/calibration_chains.csv
(the 102 calibration chains the paper's configuration was fitted on), downloads each mmCIF file from the RCSB into
DIR/cif and writes DIR/evaluation.npz and DIR/calibration.npz: concatenated (sum N, 4, 4) `frames`, `lengths` and the
columns of the list.
"""

import argparse
import csv
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np

from backbone_signature_kernel import backbone

LISTS = Path(__file__).resolve().parents[1] / "data"
URL = "https://files.rcsb.org/download/{}.cif.gz"


def data_folder(argument=None):
    """The data folder: the argument, else the environment variable BACKBONE_DATA."""
    folder = argument or os.environ.get("BACKBONE_DATA")
    if not folder:
        raise SystemExit("give the data folder with --data or the environment variable BACKBONE_DATA")
    return Path(folder)


def atomically(save, path, *args, **kwargs):
    """`save(file, ...)`, np.save or np.savez, into `path` through a temporary file that is renamed when complete, so
    an interrupted run leaves no truncated file for a later run to skip."""
    part = Path(path).with_name(Path(path).name + ".part")
    with open(part, "wb") as f:
        save(f, *args, **kwargs)
    part.replace(path)


def require(path, command):
    """`path`, which `command` (an earlier step) writes; the script stops with that hint if it is missing."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found: run {command} first")
    return Path(path)


def read_list(name):
    """Rows of a chain list of paper/data as dicts."""
    with open(LISTS / f"{name}_chains.csv") as f:
        return list(csv.DictReader(f))


def download(pdb_name, folder, attempts=3):
    """Path of the gzipped mmCIF file of an entry in `folder`, downloaded if missing (a failed attempt is retried)."""
    path = Path(folder) / f"{pdb_name}.cif.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(URL.format(pdb_name.upper()), timeout=60) as response:
                    with open(path.with_suffix(".part"), "wb") as f:
                        shutil.copyfileobj(response, f)
                break
            except OSError as error:  # URLError, HTTPError and timeouts
                if attempt == attempts - 1:
                    raise SystemExit(f"could not download {pdb_name} from {URL.format(pdb_name.upper())}: {error}")
                time.sleep(2 ** attempt)
        path.with_suffix(".part").rename(path)
    return path


def frames_of(rows, folder):
    """List of (N, 4, 4) frames of the chains of a list, files in `folder`."""
    return [backbone.frames_from_file(download(r["pdb_name"], folder), centre=True) for r in rows]


def save(path, rows, frames):
    columns = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    if "pool_index" in columns:
        columns["pool_index"] = columns["pool_index"].astype(int)
    atomically(np.savez, path, frames=np.concatenate(frames), lengths=np.array([len(f) for f in frames]), **columns)


def load(path):
    """{frames: list of (N, 4, 4), and the other arrays} of a file written by `save`."""
    with np.load(path) as stored:
        out = {key: stored[key] for key in stored.files}
    out["frames"] = np.split(out["frames"], np.cumsum(out["lengths"])[:-1])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    folder = data_folder(parser.parse_args().data)
    for name in ("evaluation", "calibration"):
        rows = read_list(name)
        frames = frames_of(rows, folder / "cif")
        save(folder / f"{name}.npz", rows, frames)
        print(f"{name}: {len(frames)} chains, {sum(map(len, frames))} residues -> {folder / name}.npz")


if __name__ == "__main__":
    main()

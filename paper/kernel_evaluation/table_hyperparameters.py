"""Table kernel_hyperparameters: the detection rate of the kernel when one setting is changed, as csv.

    python paper/kernel_evaluation/table_hyperparameters.py [--data DIR] [--out FOLDER]

Reads hyperparameters.csv of DIR/results/kernel_evaluation, as results.py writes it, and writes the table to
FOLDER/kernel_hyperparameters.csv (default DIR/figures), also printed.
"""

import argparse
import csv
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from backbone_signature_kernel.config import PAPER

from fetch import data_folder, require

COLUMNS = [("inner product whitening", PAPER), ("inner product standardised", replace(PAPER, scaling="coordinate")),
           ("inner product unscaled", replace(PAPER, scaling="identity")),
           ("regulariser 1e-2", replace(PAPER, eps=1e-2)), ("regulariser 1e-3", PAPER),
           ("regulariser 1e-4", replace(PAPER, eps=1e-4)),
           ("path length 9", replace(PAPER, path_length=9.0)), ("path length 13", PAPER),
           ("path length 17", replace(PAPER, path_length=17.0)),
           ("contact weight 0", replace(PAPER, radial=None)), ("contact weight 0.5", PAPER),
           ("contact weight 1", replace(PAPER, radial=1.0)),
           ("normalisation cosine", PAPER), ("normalisation tensor", replace(PAPER, normalisation="tensor")),
           ("time step 0.125", replace(PAPER, time=0.125)), ("time step 0.25", PAPER),
           ("time step 0.5", replace(PAPER, time=0.5)),
           ("length exponent 0", replace(PAPER, length_exponent=0.0)), ("length exponent 0.5", PAPER),
           ("length exponent 1", replace(PAPER, length_exponent=1.0)),
           ("centring centred", PAPER), ("centring uncentred", replace(PAPER, centre=False))]
ROWS = [("helix", "More helix, +0.08"), ("compact", "More compact, 0.52 Å"), ("mode_collapse", "Repeated proteins, 50 distinct"),
        ("peptide_bond", "Peptide bond, 0.03 Å"), ("peptide_angles", "Peptide angles, 0.75°"),
        ("broken", "Missing residues, 1 residue"), ("coordinate_noise", "Cα noise, 0.2 Å"),
        ("torsion_noise", "Torsion noise, 1.5°"), ("frame_rotation", "Frame rotation, 14°"),
        ("length_spread", "Narrower length range, SD 6")]


def folders(parser):
    """(parsed arguments, folder of the result files, folder of the tables), the options --data and --out added to
    `parser`."""
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="folder of the tables (default DIR/figures)")
    args = parser.parse_args()
    data = data_folder(args.data)
    return args, data / "results" / "kernel_evaluation", args.out or data / "figures"


def read(folder, name):
    """Rows of the csv file `name` in `folder`."""
    with open(require(Path(folder) / name, "results.py (without --no-ablation)")) as f:
        return list(csv.DictReader(f))


def rounded(rate):
    """A rate as written in the csv, rounded half up to two digits."""
    return str(Decimal(rate).quantize(Decimal("0.01"), ROUND_HALF_UP))


def table(rows):
    """Rows of the table, {'perturbation', and a rate per column}, from the rows of hyperparameters.csv."""
    power = {(r["configuration"], r["experiment"]): r["power"] for r in rows}
    return [{"perturbation": label, **{name: rounded(power[(c.name, key)]) for name, c in COLUMNS}}
            for key, label in ROWS]


def main():
    _, results, out = folders(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    rows = table(read(results, "hyperparameters.csv"))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "kernel_hyperparameters.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print((out / "kernel_hyperparameters.csv").read_text())


if __name__ == "__main__":
    main()

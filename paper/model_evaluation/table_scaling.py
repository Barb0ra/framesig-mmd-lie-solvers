"""Table model-sets-scaling: MMD² of each set with the whitened, standardised and unscaled inner products, as csv.

    python paper/model_evaluation/table_scaling.py [--data DIR] [--out FOLDER]

Reads mmd_<scaling>.csv of DIR/results/model_evaluation, as mmd.py --scaling whitening coordinate identity writes
them, prints the three null ranges, and writes the table to FOLDER/model_sets_scaling.csv (default DIR/figures), also
printed.
"""

import argparse
from pathlib import Path

import pandas as pd

from mmd import data_folder

SCALINGS = {"whitening": "whitened", "coordinate": "standardised", "identity": "unscaled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="folder of the table (default DIR/figures)")
    args = parser.parse_args()
    data = data_folder(args.data)
    results = data / "results" / "model_evaluation"
    for s in SCALINGS:
        if not (results / f"mmd_{s}.csv").exists():
            raise SystemExit(f"{results / f'mmd_{s}.csv'} not found: run mmd.py --scaling {' '.join(SCALINGS)} first")
    t = {s: pd.read_csv(results / f"mmd_{s}.csv") for s in SCALINGS}
    for s, name in SCALINGS.items():
        print(f"null range of MMD² (5th to 95th percentile), {name}: "
              f"{t[s]['null_5'].iloc[0]:.4f} to {t[s]['null_95'].iloc[0]:.4f}")
    tab = t["whitening"][["setting", "model"]].copy()
    tab.loc[(tab["model"] == "ReQFlow") & (tab["setting"] == "as trained"), "model"] = "QFlow"
    for s, name in SCALINGS.items():
        tab[name], tab[f"{name}_interval"] = t[s]["mmd2"].to_numpy(), t[s]["mmd2_interval"].to_numpy()
    tab = tab.round(3)
    out = args.out or data / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "model_sets_scaling.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()

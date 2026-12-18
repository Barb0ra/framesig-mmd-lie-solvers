"""Table model-sets: MMD² of each set to the PDB reference set and of each modified set to its set as trained, as csv.

    python paper/model_evaluation/table_model_sets.py [--data DIR] [--out FOLDER]

Reads mmd_whitening.csv and mmd_to_trained.csv of DIR/results/model_evaluation, as mmd.py writes them, prints the
null range and the exchange null quoted in the text, and writes the table to FOLDER/model_sets.csv (default
DIR/figures), also printed.
"""

import argparse
from pathlib import Path

import pandas as pd

from mmd import data_folder

SETTINGS = ("annealed or noise-scaled", "as trained")


def table(t, trained):
    """The table from the rows of mmd_whitening.csv and mmd_to_trained.csv; QFlow names ReQFlow's set as trained."""
    modified = trained.rename(columns={"mmd2": "mmd2_to_as_trained", "mmd2_interval": "mmd2_to_as_trained_interval"})
    modified["setting"] = SETTINGS[0]
    t = t.rename(columns={"mmd2": "mmd2_to_pdb", "mmd2_interval": "mmd2_to_pdb_interval"}).merge(
        modified[["model", "setting", "mmd2_to_as_trained", "mmd2_to_as_trained_interval"]], how="left",
        on=["model", "setting"])
    t.loc[(t["model"] == "ReQFlow") & (t["setting"] == "as trained"), "model"] = "QFlow"
    columns = ["mmd2_to_pdb", "mmd2_to_pdb_interval", "mmd2_to_as_trained", "mmd2_to_as_trained_interval"]
    return t[["setting", "model", *columns]].round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data folder (default: $BACKBONE_DATA)")
    parser.add_argument("--out", type=Path, help="folder of the table (default DIR/figures)")
    args = parser.parse_args()
    data = data_folder(args.data)
    results = data / "results" / "model_evaluation"
    for name in ("mmd_whitening.csv", "mmd_to_trained.csv"):
        if not (results / name).exists():
            raise SystemExit(f"{results / name} not found: run mmd.py first")
    t = pd.read_csv(results / "mmd_whitening.csv")
    lo, hi = t["null_5"].iloc[0], t["null_95"].iloc[0]
    print(f"null range of MMD² (5th to 95th percentile), for the text: {lo:.4f} to {hi:.4f}")
    trained = pd.read_csv(results / "mmd_to_trained.csv")
    print(f"exchanges between a modified set and its set as trained: 95th percentile at most "
          f"{trained['exchange_95'].max():.4f}, at most {trained['exchanges_at_least'].max()} exchanges reach the "
          f"observed MMD² of a model")
    out = args.out or data / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tab = table(t, trained)
    tab.to_csv(out / "model_sets.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()

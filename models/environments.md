# Sampling environments

`sample.py` runs one adapter in the environment of its model. Each environment needs, besides the model's own
packages, this repository's package without its dependencies (sampling does not use pysiglib):

    pip install --no-deps -e .

The clones and their weights sit in one folder, given by the environment variable `MODELS_DIR`. If `conda env create` fails with "excluded by strict repo priority", set `CONDA_CHANNEL_PRIORITY=flexible`.

| Folder under `$MODELS_DIR` | Repository, commit | Weights (sha256 checked by the adapter) | Environment |
| --- | --- | --- | --- |
| `FoldFlow/` | github.com/DreamFold/FoldFlow, tag 0.2.0 (9d2c260) | `ckpt/ff2_base.pth` from the assets of release 0.2.0, `ckpt/foldflow-ot.pth` and `ckpt/foldflow-base.pth` from those of release 0.1.0 | Python 3.10, torch 2.6.0 (cu124), [set up below](#foldflow-environment) |
| `hub/` | | torch hub folder for FoldFlow-2's language model, downloaded on first use (about 2.5 GB) | |
| `protein-frame-flow/` | github.com/microsoft/protein-frame-flow, f50d8db | `weights/pdb/published.ckpt` and `config.yaml` from zenodo.org/records/12776473 (`weights.tar.gz`, 555 MB, of which only `weights/pdb` is needed) | the clone's `fm.yml`, Python 3.10.12, torch 2.0.1 (cu117), then `pip install -e .` in the clone and `pip install torch-scatter -f https://data.pyg.org/whl/torch-2.0.0+cu117.html` |
| `ReQFlow/` | github.com/AngxiaoYue/ReQFlow, 2c93df9 | `ckpts/qflow_pdb/` and `ckpts/reqflow_pdb_rectify/` (checkpoint and `config.yaml`) from huggingface.co/AngxiaoYue/ReQFlow | the clone's `reqflow-env.yml`, Python 3.10.12, torch 2.0.1 (cu117); torch-scatter is not needed |
| `se3_diffusion/` | github.com/jasonkyuyim/se3_diffusion (FrameDiff), 53359d7 | `weights/paper_weights.pth`, in the repository | FoldFlow's environment |
| `framediff_igso3/` | | FrameDiff's IGSO3 tables, written on first use | |

| Model | `--model` | Adapter |
| --- | --- | --- |
| FoldFlow-2 | `ff2` | `foldflow_adapter.py` (named so as not to shadow FoldFlow's own `foldflow` package) |
| FoldFlow-1 OT, base | `ff1_ot`, `ff1_base` | `foldflow_adapter.py` |
| FrameFlow | `frameflow` | `frameflow.py` |
| QFlow, ReQFlow | `qflow`, `reqflow` | `reqflow.py` |
| FrameDiff | `framediff` | `framediff.py` (released and setting stages only: its sampler is a stochastic differential equation) |

## FoldFlow environment

The clone's own `environment.yaml` does not build (it pins Python below 3.11 and torch below 2). Create the environment from its pip list instead:

    conda create -n foldflow python=3.10 pip
    conda activate foldflow
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    pip install biopython click corner debugpy dm-tree einops fair-esm git+https://github.com/joeybose/geomstats.git \
        gputil hydra-core hydra-joblib-launcher ipdb lightning lmdb mdtraj ml-collections numpy pandas pot pytest \
        tmtools tqdm "wandb>=0.15.1" OpenMM pydantic biotite
    cd $MODELS_DIR/FoldFlow && pip install --no-deps -e .

## Running

Run the sampling commands from the root of this repository with the model's environment active and `MODELS_DIR` exported. At batch 32, FoldFlow-2 needs about 8 GB of GPU memory, FrameFlow and FrameDiff about 4.

FoldFlow's adapter needs the clone on the path (`PYTHONPATH=$MODELS_DIR/FoldFlow`), and FoldFlow's `Experiment`
creates its checkpoint folders (`ckpt/` or `None/`) in the working directory. The other adapters register their
release's top-level folders themselves.

Sets are written in batches of at most 32 proteins (fewer above 120 residues); a protein's sample depends slightly on
the other proteins of its batch, so a set is reproduced to the bit only with the same seeds in the same batches, on
the same GPU and with the same `--precision` (TF32 as the releases set it, by default).

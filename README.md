# TriBioNode v2

TriBioNode studies molecular property prediction using SMILES sequences, molecular graphs, and 3D distance features. The current experiment predicts aqueous solubility on Delaney ESOL and compares a fused prediction with the predictions from each molecular view.

This repository contains the training code, exploratory notebooks, saved predictions, figures, and manuscript drafts. The saved evaluation covers 113 test observations. The EDA notebook catalogues 16 datasets, but those entries do not establish completed evaluations across all 16.

## Model

| Component | Current implementation |
| --- | --- |
| View 1: sequence | A character-level SMILES Transformer trained from scratch |
| View 2: structure | Atom-level message passing, BRICS fragment pooling, and a motif Transformer |
| View 3: geometry | Atom features and Gaussian radial basis function (RBF) distance features from an RDKit conformer |
| Fusion | Input-dependent view gating and a cross-modal Transformer |
| Training objective | Fused prediction loss, auxiliary view-specific losses, and pairwise contrastive losses |

The three view-specific heads and the fused head are trained together. Their comparison measures behavior within the same model; the individual heads are not independently trained baselines.

Some manuscript descriptions go beyond the implementation. The sequence encoder does not load pretrained ChemBERTa weights. ECFP4 fingerprints are computed during preprocessing but are not used by the prediction model. The geometry encoder updates coordinates internally, though those updates do not feed the returned representation.

## Repository files

| Path | Contents |
| --- | --- |
| [01_EDA_Comprehensive_Molecular_Benchmarks.ipynb](01_EDA_Comprehensive_Molecular_Benchmarks.ipynb) | Dataset catalogue, distributions, molecular descriptors, and exploratory plots |
| [02_Train_TriBioNode_MultiView_Architecture.ipynb](02_Train_TriBioNode_MultiView_Architecture.ipynb) | Featurization, model definitions, ESOL training, evaluation, and ensemble experiments |
| [train_and_save_model.py](train_and_save_model.py) | Standalone ESOL training script with prediction exports and checkpoint saving |
| [outputs/](outputs/) | Saved prediction CSVs, summary metrics, and molecular embeddings |
| [figures/](figures/) | Research figures and plotting scripts |
| [latex/](latex/) | LaTeX manuscript sources, bibliography, and compiled PDFs |
| [reports/](reports/) | Research notes, Markdown drafts, Word documents, and a Word export script |
| [study/](study/) | Reference papers used during the literature review |

The interactive research website has a separate repository: [TriBioNode Research Website](https://github.com/sushmoynandiaws/TriBioNode-Research-Website).

## Saved ESOL results

The current prediction CSVs contain 113 aligned observations. Recalculating the metrics from those predictions gives:

| Prediction head | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| View 1: sequence | 1.5390 | 1.2294 | 0.4104 |
| View 2: structure | 1.9116 | 1.3982 | 0.0902 |
| View 3: geometry | 1.3012 | 1.0261 | 0.5785 |
| TriBioNode: fused | 1.2279 | 0.9519 | 0.6246 |

RMSE and MAE use the target's log₁₀(mol/L) scale; lower values mean smaller errors. R² is dimensionless and higher is better. These numbers describe one saved run and do not establish performance across seeds or other datasets.

The training code specifies an 80/10/10 Bemis-Murcko scaffold split. The original dataset is excluded from Git, so the saved split cannot be independently reconstructed from a fresh checkout alone. Notebook outputs and manuscript tables may describe an earlier run; use the current CSVs when comparing predictions.

Start with [views_evaluation_summary.csv](outputs/views_evaluation_summary.csv) for aggregate metrics. [tribionode_fused_predictions.csv](outputs/tribionode_fused_predictions.csv) contains each molecule's SMILES, measured target, fused prediction, and three gating weights. The other prediction CSVs contain the corresponding view-specific results in the same row order.

[multiview_embeddings.npz](outputs/multiview_embeddings.npz) contains `h_v1`, `h_v2`, and `h_v3` with shape `(113, 128)`, plus `h_fused` with shape `(113, 256)`. It also stores molecule identities, targets, and gating weights.

## Python setup

Run commands from the repository root. Python 3.11 is a starting point for the notebook environment. Dependency versions are not pinned in this repository, so an exact environment for the saved run is not available.

```sh
git clone https://github.com/fksifat/ADD_thesis.git
cd ADD_thesis
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```sh
source .venv/bin/activate
```

Install the packages used by the notebooks and training script:

```sh
python -m pip install torch numpy pandas matplotlib seaborn scipy scikit-learn rdkit jupyterlab
```

The code selects CUDA when PyTorch reports an available GPU; otherwise it uses the CPU. RDKit is needed for meaningful molecular features and scaffold grouping. Without it, the code falls back to random atom features and length-based groups. Check that RDKit imports successfully before training:

```sh
python -c "from rdkit import Chem; assert Chem.MolFromSmiles('CCO') is not None"
```

The optional `transformers` import does not change the current character-level sequence encoder.

## Data and training

Place the Delaney ESOL CSV at this exact location:

```text
dataset/
  Regression/
    delaney-processed.csv
```

The training code reads two columns: `smiles` and `measured log solubility in mols per litre`. Dataset files are not downloaded automatically. Paths for the other catalogued datasets are listed in the EDA notebook's `DATASET_CATALOG` variable.

Back up `outputs/` before starting a new run. Both the training notebook and standalone script overwrite the prediction CSVs, summary, and embeddings in that directory.

To train from the command line:

```sh
python train_and_save_model.py
```

The script runs 10 epochs with a batch size of 32 and embedding width of 128. It writes the evaluation artifacts and saves `outputs/model.pt` and `outputs/tribionode_v2_model_weights.pt`. Dataset files and model weights are ignored by Git. Training starts when the script executes; it has no command-line configuration options.

For an interactive run:

```sh
jupyter lab
```

Open the EDA notebook to examine the dataset catalogue, or the training notebook to inspect the model and run its cells in order. The EDA notebook expects dataset files before it builds its catalogue summary.

## Figures and manuscripts

The plotting scripts are in [figures/](figures/). `gen_empirical_figures_v2.py` reads saved predictions and embeddings, but it also contains hardcoded ablation scores and cross-dataset gating values. Several representation diagrams use illustrative attention weights or random latent values. Check the source of a figure before treating it as experimental evidence. The `gen_view*.py`, `gen_fusion.py`, and `gen_all_views_v3.py` scripts contain machine-specific output paths that need adjustment on another computer.

Read the [paper draft](latex/TriBioNode_v2_Paper_Draft.pdf) or the [easy-English draft](latex/TriBioNode_v2_Easy_English.pdf), with their LaTeX sources alongside them. Keep `figures/` and `latex/references.bib` available when compiling the LaTeX project. Manuscript benchmark tables and uncertainty claims require validation against actual experiment outputs.

To rebuild the Word draft, install its additional dependencies and run the exporter from the repository root:

```sh
python -m pip install python-docx latex2mathml mathml2omml
python reports/build_docx.py
```

This command reads `reports/TRIBIONODE_V2_PAPER_DRAFT.md` and overwrites `reports/TriBioNode_v2_Paper_Draft.docx`.

## Known limitations

- Best-checkpoint selection uses `model.state_dict().copy()`, which retains references to live tensors. Later training steps can change the saved state. This needs correction before relying on best-validation checkpoint selection.
- Coordinate updates in the geometric encoder do not influence its prediction output. Failed conformer generation can also leave zero coordinates without stopping the run.
- The notebook's multi-benchmark table contains manually supplied scores. Its ensemble MAE and R² entries scale single-model metrics rather than measuring the ensemble predictions. Those entries are excluded from the results above.
- Gating weights describe routing between representations. They do not measure causal feature importance, and a separate cross-modal pathway also contributes to the fused prediction.
- The repository has no automated test suite or pinned training environment. The saved metrics can be checked against the CSVs, but reproducing training requires the original data and further verification.

## Contributors

Repository contributors include [Farhan Kabir Sifat](https://github.com/fksifat) and [Sushmoy Nandi](https://github.com/Sushmoy-Nandi). The [GitHub contributors page](https://github.com/fksifat/ADD_thesis/graphs/contributors) tracks contributions recorded in the commit history.

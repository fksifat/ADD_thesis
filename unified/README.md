# One model for classification and regression

Start in the repository root. The main training command is `python -m unified.run`. For inference the only model file needed is `runs/unified/TriBioNode_unified.pt`. No individual benchmark checkpoints are loaded. The archive includes the full inference code.

## Use the trained model

```bash
python -m unified.predict 'CCO' 'c1ccccc1' --output predictions.csv
python -m unified.predict 'CCO' --draws 30 --output uncertainty.csv
```

Binary columns are probabilities. The HIV activity category has three probabilities and a predicted class. Regression columns are on the original scale. Optional repeated passes enable dropout in the residual MLP and return the prediction standard deviation in columns ending in `_sd`. This is a single-model uncertainty proxy. A deep ensemble would need independent trained networks. The spread is uncalibrated and has no guaranteed coverage.

For Python callers, `from unified.predict import restore, predict` allows one load followed by repeated calls to `predict(list_of_smiles, assets)` where `assets = restore(checkpoint_path)`. Each input retains its row position. Invalid graphs have blank predictions. Missing spatial coordinates disable the geometric branch alone.

## Input integrity and target definitions

The loader uses only `dataset/classification_combined.csv` and `dataset/regression_combined.csv`. It verifies the repeated file halves byte for byte, keeps the first block and joins both sources by exact SMILES. Scaffolds are assigned globally, so alternate spellings with the same scaffold cannot cross partitions. Exact string matching does not merge every chemically equivalent representation.

Only SMILES is used to construct inputs. Dataset names, measured values and the 23 supplied descriptor columns are excluded. The 90 supplied target columns map to 86 supervised targets.

| Output | Treatment |
|---|---|
| 47 binary targets | Binary cross-entropy on observed entries |
| HIV_activity_category | Three logits with cross-entropy for CI, CM and CA |
| 38 continuous targets | Smooth L1 on normalized values, including BACE_pIC50 |
| Four matching QM8 PBE0 pairs | One loss for each pair. Both column names returned at inference |

The HIV category and HIV_active labels are related. SAMPL_calc is a calculated quantity, distinct from SAMPL_expt. The model never reads either as an input. The alias list and all trained endpoint names are in the summary. The model has 88 output values because the three-class prediction uses three logits.

## Architecture

1. **Sequence.** The frozen [DeepChem ChemBERTa-77M-MLM](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM) checkpoint supplies 384-dimensional embeddings. The loader checks SHA-256 digests. A SMILES-aware token splitter preserves halogens and bracket expressions using the published vocabulary. Long sequences are divided into 510-token chunks with special tokens. Masked means are cached in half precision for CPU training and a trainable projection maps them to 48 dimensions. The final checkpoint embeds the encoder parameters, configuration and vocabulary.
2. **Graph.** The model concatenates 71 atomic features with eight attachment and ring-position features including ortho, meta and para indicators. Two bond-weighted message-passing layers precede atom-to-motif pooling. Actual RDKit BRICS fragments have 32-dimensional summaries of composition, attachment, neighborhoods and size. A four-head Transformer mixes the motifs. The learned fingerprint combines atom and motif pools.
3. **Spatial.** One ETKDGv3 conformer per eligible connected graph uses seed 42 and up to three embedding attempts on the graph as parsed, with implicit hydrogens. MMFF94 relaxes coordinates for up to 50 iterations. An iteration-limit status means the geometry is approximate. Disconnected molecules, single atoms, graphs above 150 atoms, unsupported atom types and failed computations have a masked spatial view. The network computes 16 Gaussian radial basis functions on the five nearest neighbors, learns an E(3)-equivariant coordinate update, recomputes the distances and pools invariant messages.
4. **Interaction and prediction.** Four-head attention masks self-edges so each query reads other views. Residual connections and normalization surround attention and the feed-forward layer. A learned gate combines available views, followed by a residual MLP producing all logits and regression values. These layers learn jointly.

## Training and auditing

Scaffold families larger than 0.5% of all eligible rows stay in training. Seed 42 shuffles smaller families into two held-out sets of approximately 10% each. This reduces the impact of very large common or acyclic families. Regression statistics and initial classification biases come from training labels only. QM9_A uses log(1 + A) before normalization because its source range is extreme. The objective masks unobserved targets and balances the 16 sources by weighting each observed target inversely by its training count and number of endpoints in that source.

AdamW trains the shared network with a three-epoch selection budget. Validation selects one snapshot. The code evaluates that snapshot on untouched test rows, then resumes the same optimizer and model for one additional pass over all eligible rows at reduced learning rate. The exported weights include that pass. Evaluation scores refer exclusively to the earlier snapshot. Internal state files support resumption and audit only.

Run `python -m unified.verify` to replay the held-out predictions and compare fresh inference with cached features. Run `python -m unified.export` to regenerate the report and bundle. Training requires the local combined CSVs and initial access to the pretrained weights. The cache is local to `runs/unified`. Move that directory aside before changing features, versions or input files. Interrupted preparation resumes by block. Training resumes by epoch. Use only locally generated caches.

## Files

- `outputs/unified/metrics.csv` contains endpoint counts and held-out scores. ROC-AUC is omitted for single-class targets. Regression units differ between targets.
- `outputs/unified/history.csv` records supervised loss and row coverage.
- `outputs/unified/verification.json` contains the checkpoint digest and checks.
- `runs/unified/rows.csv.gz` maps every row to its partition, scaffold and geometry status.
- `runs/unified/test_predictions.npz` contains IDs, predictions, labels and gate weights for the evaluation snapshot.

## Exported result tables

After verification, `python -m unified.export` rebuilds [source results](../outputs/benchmark_results.csv) and [endpoint results](../outputs/endpoint_results.csv) from the selected snapshot, regenerates the figures, and includes current score tables in the inference ZIP. The full project also contains the technical report under `reports/`. Follow the full project README for document build instructions. The portable ZIP contains inference code and score tables only.

# TriBioNode unified training results

One network processes all tasks using a shared set of encoders and one residual output layer. The frozen ChemBERTa encoder is stored inside the checkpoint. The projection, graph and spatial encoders, fusion layers, gate and predictor have 91,900 trainable parameters.

| Input coverage | Records |
|---|---:|
| Classification after repeated block removal | 370,973 |
| Regression after repeated block removal | 170,981 |
| Exact SMILES found in both files | 3,729 |
| Combined SMILES | 538,225 |
| Invalid molecular graphs | 32 |
| **Final training records** | **538,193** |
| Observed target values in the final pass | 3,354,043 |

## Held-out evaluation

The model used 430,555 training, 53,819 validation and 53,819 test rows. The training procedure selected epoch 3 by validation loss. All 53,819 test rows were replayed with zero overlap between partition scaffold keys. The table reports the saved state before continuing optimization on all eligible rows.

| Target | Test labels | Measure | Score |
|---|---:|---|---:|
| BBBP_p_np | 141 | ROC-AUC | 0.9592 |
| BACE_Class | 221 | ROC-AUC | 0.8152 |
| HIV_active | 4,118 | ROC-AUC | 0.7038 |
| hERG_central | 31,422 | ROC-AUC | 0.8320 |
| HIV_activity_category | 4,118 | Accuracy | 0.9568 |
| ESOL_measured_logS | 33 | RMSE | 0.9105 |
| SAMPL_expt | 11 | RMSE | 2.1307 |
| Lipo_exp | 479 | RMSE | 0.8784 |
| QM9_A | 13,639 | RMSE | 0.8477 |

Mean binary ROC-AUC across the 47 scorable binary targets was 0.6807. [Per-target scores](metrics.csv) include all modeled endpoints. Undefined metrics are blank. RMSE is in each target's original units. A negative R² indicates worse squared error than a constant test-mean reference. No averaging across incompatible regression units is used.

The mean view weights on held-out rows were 90.5% sequence, 3.5% graph and 6.0% geometry. These weights follow cross-attention, so they do not measure isolated causal contributions. Geometry status is recorded per molecule. MMFF94 calculations that reached the iteration limit still supplied approximate coordinates.

## Training history

| Phase | Epoch | Rows | Training loss | Validation loss |
|---|---:|---:|---:|---:|
| training | 1 | 430,555 | 0.29596 | 0.26089 |
| training | 2 | 430,555 | 0.24423 | 0.23761 |
| training | 3 | 430,555 | 0.22441 | 0.22416 |
| all | 4 | 538,193 | 0.20608 | — |

The final pass continues from the selected weights on every eligible molecule. The final weights therefore have no independent score on this dataset. The combined evaluation uses a different partition from the earlier separate models. A direct comparison requires retraining the baselines under the same partition.

## Spatial availability

| RDKit status | Records |
|---|---:|
| iteration_limit | 369,722 |
| converged | 112,863 |
| embedding_failure | 37,246 |
| single_or_disconnected | 16,994 |
| no_mmff_params | 1,329 |
| oversize | 39 |
| invalid | 32 |

## Complete result tables

[Source summaries](../benchmark_results.csv) cover all 16 sources. [Endpoint results](../endpoint_results.csv) give scores and counts for all 86 targets. The [HIV confusion matrix](../hiv_confusion.csv) gives a balanced accuracy of 0.3465. Compare each class recall with the aggregate accuracy before interpreting this result.

[Partition totals](../partition_audit.csv) count each eligible molecule once. [Source counts](../data_audit.csv) overlap across datasets. The [label audit](../label_audit.csv) counts missing labels within each source and partition.

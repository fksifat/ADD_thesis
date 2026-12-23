# Original TriBioNode v2 project review

> Historical review of the previous implementation. The files referenced below are preserved in [the archive](../archive/legacy/). For the revised pipeline and current measurements see [the project guide](../README.md) and [the unified technical report](TriBioNode_Unified_Report.pdf).

Reviewed commit `c476f08` and the local data and checkpoints. **Submission recommendation — revise the empirical claims before submission.** The strongest supported contribution is a working three-view model for ESOL solubility prediction with a reproducible held-out evaluation. The evidence available here cannot establish performance across 16 benchmarks.

## 1. Verified results

I reconstructed the split from the raw Delaney file, loaded `outputs/model.pt` on CPU, and ran validation and test inference using the definitions in `train_and_save_model.py`. I matched test identities and targets against the original data and checked that the three view CSVs have the same ordering. The largest absolute difference between replayed and exported fused predictions was below 0.00000024. The saved numeric embeddings and gate weights agreed within 0.000001.

| Partition | Molecules | Distinct scaffold keys |
|---|---:|---:|
| Training | 902 | 59 |
| Validation | 113 | 97 |
| Test | 113 | 113 |

No scaffold key appeared in two partitions. This uses the project's non-chiral Murcko definition, including the empty key for acyclic molecules. The split is deterministic for this row order. The splitter accepts a seed but never reads it.

| ESOL predictor | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear regression fitted during review | 1.4886 | 1.0976 | 0.4483 |
| Sequence head | 1.5390 | 1.2294 | 0.4104 |
| Graph and motif head | 1.9116 | 1.3982 | 0.0902 |
| Atom and distance head | 1.3012 | 1.0261 | 0.5785 |
| **Fused prediction** | **1.2279** | **0.9519** | **0.6246** |

RMSE is root mean squared error, MAE is mean absolute error and R² is the coefficient of determination. Errors are in log solubility units. The review baseline used ordinary least squares with an intercept fitted only on training rows. Its RDKit inputs were MolLogP, molecular weight, rotatable bond count and aromatic atom fraction. This is an exploratory comparison on the same split.

Fusion reduced RMSE by 0.0733 (5.63%) against the best auxiliary head and had smaller absolute error on 66 of 113 molecules. A paired bootstrap over test rows (10,000 resamples, NumPy seed 42) gave a 95% percentile interval of 0.007 to 0.143 for the RMSE reduction. This captures test sampling variability for one fixed checkpoint. Training and split variability remain unknown. All three heads received supervision within the same model (`train_and_save_model.py` lines 669–684). Establishing the value of each view requires training independent variants.

## 2. Findings that affect the thesis conclusions

### Critical — benchmark claims lack matching runs

- `latex/main.tex` lines 402–404, 498 and 522–564 describe five-seed experiments, ESOL RMSE 0.542, and component ablations. The executable training path at lines 753–806 of the Python script trains ESOL for ten epochs, with learning rate 0.001, weight decay 0.0001, cosine scheduling and no warmup or early stopping. The training notebook's final table is a literal list starting at notebook source line 1497.
- The stored training notebook output reports 1.2444. This matches `reports/MULTIVIEW_ARTIFACTS_EMPIRICAL_ANALYSIS.md` line 26. The current checkpoint and CSVs represent a different result, 1.2279. The manuscript's 0.542 cannot be derived from either. Keep run IDs attached to every result and mark unverified tables as proposed experiments or remove them.
- `figures/gen_empirical_figures_v2.py` lines 93–97 use old legend numbers over newly loaded data. Lines 238 and 271–273 set ablation errors and gate weights manually. The plotted 3D-only RMSE of 0.815 also disagrees with 0.648 in the manuscript at line 538. Generate each bar from a saved experiment and fail the build when evidence is missing.

### High — checkpoint selection is broken

`train_and_save_model.py` line 797 and training notebook source line 994 use a shallow copy. The saved tensors share storage with live parameters, so later optimizer updates change the saved state. The local checkpoint records a best validation RMSE of 1.074467, while its weights score 1.075312. The notebook separately shows its best epoch at 8 and ends at 10.

Use `copy.deepcopy(model.state_dict())` at improvement time, record the best epoch and reload before testing. Add a test that takes another optimizer step and confirms the saved weights stay unchanged. Reevaluate validation after reloading and require agreement with the recorded minimum. The earlier optimum cannot be recovered from the final weights alone.

### High — the implemented architecture differs from the paper

| Component | Evidence from the training script | Required correction |
|---|---|---|
| Sequence | Lines 90, 250–271 and 424 use character IDs and a locally initialized Transformer. Installing Transformers does not change the code path. | Describe the actual encoder or implement and rerun the pretrained variant. |
| Graph | Lines 127–164, 193–194 and 465–474 compute ECFP4 but never pass it to the model. Two of eight joint slots and 30 of 32 motif descriptors remain zero. | Remove unused features or implement them. Avoid claiming explicit relative substitution positions from ring and bond flags. |
| Geometry | Lines 357–378 update coordinates, but every layer uses the original distance features and only scalar features reach the output. | Describe a fixed-distance encoder or recompute distances after coordinate updates and test the resulting gradients. |
| Size | The checkpoint has 1,389,322 parameters and width 128. The paper reports 52.4 million parameters at line 695 and describes width 256. | Generate model size from the actual checkpoint and benchmark latency with a documented protocol. |

A backward pass found no gradients for any coordinate network parameter or the unused radial basis projection. On a batch of 16, zeroing coordinates while keeping precomputed distance features fixed changed predictions by exactly zero. Zeroing the distance features changed predictions by up to 1.343. Geometry does contribute through the original distances.

### High — interpretability and uncertainty claims exceed the evidence

- Mean test gate weights were **1.13% sequence, 0.37% graph and 98.50% distance**. The allocation chart uses 38%, 44% and 18% for ESOL. The Transformer fusion branch receives all views separately (lines 481–491), so gate weights alone cannot quantify total influence.
- The figure script slices the 256-dimensional fused vector to its first 128 entries at line 49. This retains the gated branch alone. Use the full vector for fused embedding analyses. Current sequence–distance linear centered kernel alignment, a similarity measure, is 0.495 versus 0.519 in the paper at line 609.
- `figures/gen_all_views_v3.py` lines 43–59, 223, 419 and 555 use fixed example attention values and random embedding images. Label these as illustrations or extract real activations.
- The notebook ensemble starts at source line 1122 and combines a ten-epoch model with two three-epoch models. Stored ensemble RMSE is 1.4594, worse than the notebook single model's 1.2444. The five-member calibration and timing claims in `latex/main.tex` lines 329 and 646–700 need separate evidence. Save every member's predictions and evaluate coverage, interval width and absolute-error correlation using a consistent training protocol.

## 3. Data quality and reproducibility

1. **Separate exploration from evaluation.** Running the exploratory notebook code indexed 16 files and 604,001 rows. This counts records across sources, without deduplication. Notebook source lines 739–741 assign coverage scores manually. Lines 795 onward explicitly simulate scaffold statistics. ESOL has 269 distinct keys under the training definition, or 23.85% of rows, versus the chart's 725 (64.3%). Recompute with the same function used for splitting. At line 614 the reported overall Lipinski screen omits logP and uses a 25,000-row classification sample. Label it as a three-criterion sample statistic or implement the full declared screen.
2. **Make data failures visible.** Without RDKit, lines 110–121 and 520–522 generate random atom features and group by string length modulo ten. Require RDKit for experiments. Lines 199–212 allow missing conformers to become zero coordinates. Log embedding failures and optimization status. Count truncations at the 128-character, 64-atom and 16-motif limits. The exploratory sample's 99th percentile sequence length was 153.
3. **Preserve sample identity.** Lines 580–599 discard invalid molecules, while line 822 builds export identifiers from every test index. One rejected molecule can break CSV construction. Carry row IDs through collation and evaluation. Reject nonfinite predictions explicitly instead of dropping them at lines 625–630. Current ESOL exports passed alignment checks.
4. **Implement multi-task evaluation before expanding the claims.** For vector targets the unconditional extra dimension at line 599 produces a shape mismatch or unintended broadcasting. The loss lacks missing-label masks and lines 621–645 flatten endpoints together. Use batch-by-task tensors, mask each endpoint, report per-task metrics and document any undefined AUC. Test with missing labels and single-class subsets.
5. **Make a clean checkout usable.** The repository excludes datasets and weights. Add dependency versions, acquisition instructions, checksums, split indices, seeds, a run command and a checkpoint evaluation command. Put training behind a main guard so importing model definitions cannot overwrite outputs. Share one implementation with the notebook. Replace absolute paths in the figure generators with project-relative paths.
6. **Choose a canonical manuscript.** The abstract in `latex/main.tex` line 65 is commented out, while the alternative draft contains the unsupported results. Rewrite the abstract after settling the evidence. At line 402 distinguish Pearson correlation from R². All citation keys in the main source resolved to bibliography entries in a local key check. That check does not verify publication details or baseline numbers.

## 4. Recommended order of work

1. Archive the current checkpoint, predictions, split and environment together. Remove unsupported headline numbers from the submission draft.
2. Fix checkpoint selection and add tests for split isolation, export alignment, finite predictions, gradient flow and reload consistency.
3. Freeze the implemented architecture and training protocol. Run equal-budget independent single-view, full-model, no-gate and no-contrastive-loss experiments on identical partitions across predefined seeds. Select models using validation only.
4. Generate all reported results from those run files. Keep externally sourced baselines clearly distinguished and check split compatibility. Expand to additional datasets only as their evaluation pipelines are validated.

**Review boundary.** I reviewed the local Python and notebook sources, result artifacts, figure generation logic and manuscript claims. I ran the exploratory code headlessly, replayed the checkpoint, tested gradient flow and fitted a baseline. The local environment used Python 3.12.3, PyTorch 2.14.1 CPU, RDKit 2026.09.1, scikit-learn 1.9.1, NumPy 2.5.4 and pandas 3.1.0. I did not retrain the neural network, reproduce GPU timing, render every document, or independently verify the external literature. Experiments unavailable in this workspace may exist elsewhere.

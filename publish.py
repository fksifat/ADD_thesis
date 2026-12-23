"""Build the unified technical report from the tables produced by unified.export."""

import json
from pathlib import Path
import pandas as pd
from reports.render import Report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def score(v):
    return "—" if pd.isna(v) else f"{v:.4f}"


def count(v):
    return f"{v:,}"


def build():
    summary = json.loads((OUT / "unified/summary.json").read_text())
    verify = json.loads((OUT / "unified/verification.json").read_text())
    schema = summary["schema"]
    b = pd.read_csv(OUT / "benchmark_results.csv")
    e = pd.read_csv(OUT / "endpoint_results.csv")
    sp = pd.read_csv(OUT / "partition_audit.csv")
    hist = pd.read_csv(OUT / "unified/history.csv")
    conf = pd.read_csv(OUT / "hiv_confusion.csv")
    esol = pd.read_csv(OUT / "esol_predictions.csv")
    metrics = pd.read_csv(OUT / "unified/metrics.csv")
    pd.testing.assert_frame_equal(e[metrics.columns], metrics, check_dtype=False)
    assert len(e) == b.tasks.sum() == 86 and len(b) == 16
    assert (
        sp.labels.sum() == summary["observed_labels"]
        and sp.rows.sum() == verify["training_rows"]
    )
    assert sp.iloc[-1].rows == verify["checked_test_rows"]
    assert e.epoch.eq(summary["selected_epoch"]).all()
    assert pd.read_csv(OUT / "model_manifest.csv").iloc[-1].sha256 == verify["sha256"]
    test = summary["test_rows"]
    n = summary["final_training_rows"]
    epoch = summary["selected_epoch"]
    binary = e[e.kind == "binary"]
    reg = e[e.kind == "regression"]
    t = e.set_index("target")
    majority = conf.loc[conf.train.idxmax()]
    acc = e.accuracy.dropna().item()
    balanced = conf.recall.mean()

    doc = Report(ROOT)
    page, h, p, table, fig = doc.page, doc.heading, doc.text, doc.table, doc.figure
    page("TriBioNode unified model", "Evaluation summary")
    p(
        f"One molecular model predicts 86 properties from a SMILES string, a text representation of a molecule. It learns classification and regression together across 16 data sources. Every score in this report comes from the same epoch {epoch} snapshot."
    )
    table(
        "overview",
        ["Measure", "Held-out result"],
        [3.4, 3.1],
        [
            [
                "Independent test set",
                f"{test:,} rows with {sp.iloc[-1].labels:,} labels",
            ],
            [
                "Mean binary ROC-AUC",
                f"{binary.roc_auc.mean():.4f} across {binary.roc_auc.count()} targets",
            ],
            [
                "Mean average precision",
                f"{binary.average_precision.mean():.4f} across {binary.average_precision.count()} targets",
            ],
            ["HIV category accuracy", f"{acc:.2%} overall, {balanced:.2%} balanced"],
            [
                "ESOL solubility error",
                f"{t.at['ESOL_measured_logS','rmse']:.4f} RMSE on {len(esol)} labels",
            ],
            ["Mixed-task test loss", f"{summary['test_loss']:.6f}"],
        ],
        left=2,
    )
    h("Binary ranking by source")
    fig(
        "binary_auc",
        "Dots show mean ROC-AUC. Lines span the lowest and highest target scores within a source. Counts in parentheses give the number of targets. The dashed line marks random ranking.",
    )
    p(
        "The model ranked both ClinTox targets perfectly on a small test set. SIDER showed much wider variation. HIV category accuracy closely matched a rule that always picks the most frequent class."
    )
    h("Which weights do these scores describe?")
    p(
        f"After evaluation, training continued on all {n:,} eligible records. This final checkpoint is used for inference. It has seen the test rows and needs fresh data for an independent performance estimate."
    )
    doc.note(
        "Reading guide   •   Data and methods 2–5   •   Source summary 6   •   Classification 7–9   •   Regression 10–12   •   Reproduction 13–14"
    )

    page("How the combined dataset was built", "Data integrity")
    c, r, overlap = (
        schema["classification_source"]["rows"],
        schema["regression_source"]["rows"],
        schema["overlap"],
    )
    p(
        "Each combined CSV contained a repeated header followed by a duplicate block. The loader compared the SHA-256 hashes of both blocks before keeping one copy. It required unique, nonempty SMILES keys within each retained file."
    )
    h("Join and eligibility")
    table(
        "coverage",
        ["Operation", "Rows"],
        [5, 1.5],
        [
            ["Classification file after duplicate removal", count(c)],
            ["Regression file after duplicate removal", count(r)],
            ["Shared SMILES keys counted in both files", count(overlap)],
            ["Outer join of both files", count(schema["rows"])],
            [
                "Excluded because the molecular graph was invalid",
                count(schema["rows"] - n),
            ],
            ["Eligible for the final training pass", count(n)],
        ],
    )
    p(
        f"The outer join retains rows found in either file. The calculation gives {c:,} + {r:,} − {overlap:,} = {schema['rows']:,} distinct strings. Different SMILES strings can describe the same chemical structure, so this count measures unique text keys."
    )
    h("One scaffold split for every task")
    p(
        "A scaffold is the molecular framework shared by related structures. RDKit generated Murcko scaffold keys without chirality. Every row with the same key stayed in one partition, including rows from different sources. Molecules without rings share the empty framework key."
    )
    table(
        "split",
        ["Partition", "Rows", "Labels", "Scaffolds", "With 3D"],
        [1.5, 1.15, 1.45, 1.25, 1.15],
        [
            [
                x.partition.title(),
                count(x.rows),
                count(x.labels),
                count(x.scaffolds),
                count(x.with_geometry),
            ]
            for x in sp.itertuples()
        ],
    )
    p(
        f"Families above 0.5% of eligible rows stayed in training. Seed 42 randomized the smaller groups to fill two 10% holdouts. Verification found {verify['shared_scaffolds']} scaffold keys shared across partitions. The test set therefore emphasizes smaller families."
    )
    h("Why some benchmarks have small test sets")
    p(
        "The split targets apply to the full collection. Grouping by scaffold can leave a source far from an 80/10/10 split. For example, only 11 FreeSolv rows and 33 ESOL rows reached the test set. A few large errors can substantially change their scores."
    )

    page("From SMILES to 88 outputs", "Model architecture")
    p(
        "Only the molecular string enters the feature pipeline. Dataset identifiers, the supplied descriptor columns and property labels stay outside the input. Each available representation becomes a vector of 48 numbers."
    )
    fig(
        "architecture",
        "Each branch encodes the same input. Attention lets branches exchange information before a learned gate combines them for the shared predictor.",
    )
    h("1. Chemical sequence")
    p(
        "A chemistry-aware tokenizer preserves halogens and bracket groups. It divides long strings into blocks of up to 510 tokens plus start and end markers. The frozen DeepChem ChemBERTa-77M-MLM encoder averages token states across blocks, skipping padding. Training reads cached 384-dimensional vectors in half precision and learns a projection to 48 dimensions."
    )
    h("2. Hierarchical molecular graph")
    p(
        "Each atom has 71 atomic features and eight attachment or ring-position features, including ortho, meta and para indicators. Two rounds of bond-weighted message passing update 24-dimensional atom states. RDKit BRICS cuts selected bonds to identify fragments, called motifs."
    )
    p(
        "Mean atom states within each motif join 32 features describing composition, size, connections and neighborhoods. A four-head Transformer mixes motifs. A linear layer combines the molecule-wide atom and motif averages."
    )
    h("3. Spatial structure")
    p(
        "The spatial network encodes distances to up to five nearest neighbors using 16 Gaussian functions. It moves each atom by a learned weighted average of relative position vectors, scaled by 0.25, then computes distances again. The updates follow rotations, reflections and translations of the molecule. The pooled result depends on distances and atom features."
    )

    page("Spatial coverage and view fusion", "Model architecture")
    geo = verify["geometry"]
    present = geo["converged"] + geo["iteration_limit"]
    p(
        "The pipeline uses one ETKDGv3 conformer for connected molecules with 2 to 150 atoms and available MMFF parameters. It uses seed 42, implicit hydrogens, up to three embedding attempts and a five-second timeout. MMFF94 refinement stops after at most 50 iterations."
    )
    reasons = {
        "converged": ("MMFF94 converged", "Use coordinates"),
        "iteration_limit": (
            "MMFF94 reached iteration limit",
            "Use approximate coordinates",
        ),
        "embedding_failure": ("Embedding failed", "Mask 3D"),
        "single_or_disconnected": ("Single atom or disconnected", "Mask 3D"),
        "no_mmff_params": ("Missing MMFF parameters", "Mask 3D"),
        "oversize": ("More than 150 atoms", "Mask 3D"),
        "invalid": ("Invalid graph", "Exclude row"),
    }
    table(
        "geometry",
        ["Geometry status", "Treatment", "Rows"],
        [2.88, 2.52, 1.10],
        [[*reasons[k], count(geo[k])] for k in reasons],
        left=2,
    )
    p(
        f"Coordinates were available for {present:,} of {n:,} eligible rows ({present/n:.1%}). Of those, {geo['iteration_limit']/present:.1%} reached the iteration limit. The other {n-present:,} eligible rows still contributed their sequence and graph views."
    )
    h("Cross-attention and the learned gate")
    p(
        "Each of four attention heads reads the other available views. A diagonal mask blocks a view from attending to itself. Residual connections and layer normalization surround attention and a feed-forward layer. A softmax gate assigns weights that sum to one, with zero weight for an unavailable spatial view."
    )
    table(
        "gates",
        ["View", "Mean test weight"],
        [4.45, 2.05],
        [
            [k, f"{v:.2%}"]
            for k, v in zip(["Sequence", "Graph", "Spatial"], summary["mean_gate"])
        ],
    )
    p(
        "The sequence view receives most of the final weight. It can already contain graph and spatial information after attention. Only a controlled experiment removing individual views could measure the effect of each branch."
    )
    h("Residual prediction layer")
    p(
        f"A multilayer perceptron expands the fused vector from 48 to 96 features and returns it to 48 with GELU activation and 15% dropout. The model adds that result to the input vector and projects to 88 outputs. The shared network has {summary['trainable_parameters']:,} trainable parameters. ChemBERTa stays frozen."
    )

    page("What the network learned", "Training and selection")
    p(
        f"The two files supplied 90 target columns. Four duplicate QM8 columns share predictions with their matching columns. This leaves 86 targets and {summary['observed_labels']:,} observed labels across eligible rows. An absent label contributes zero loss."
    )
    table(
        "objective",
        ["Prediction", "Targets", "Outputs", "Training loss"],
        [2.05, 0.87, 0.87, 2.71],
        [
            ["Binary probability", "47", "47", "Binary cross-entropy"],
            ["Continuous value", "38", "38", "Smooth L1 on scaled values"],
            ["HIV category", "1", "3", "Three-class cross-entropy"],
        ],
        left=(0, 3),
    )
    h("How sources share the loss")
    p(
        "Each source gets equal total weight over the training partition. Each of its targets receives an equal share, distributed among observed labels. This prevents a source with many measurements from dominating solely through its size."
    )
    doc.note("Weight per observed label = N / (16 × K × n)")
    p(
        "N is the number of training rows, K is the source’s target count and n is the number of observed training labels for that target. The batch loss sums weighted errors and divides by batch size. Missing entries have zero weight."
    )
    p(
        "Training rows determine the initial class biases, regression means and standard deviations. QM9_A first uses log(1 + A) to reduce the influence of extreme values. Decoding reverses scaling and the logarithm. Those training statistics remain fixed during the final pass."
    )
    h("Optimization history")
    table(
        "history",
        ["Epoch", "Rows", "Learning rate", "Train loss", "Validation"],
        [0.88, 1.21, 1.51, 1.38, 1.52],
        [
            [
                str(x.epoch),
                count(x.rows),
                f"{(.00025 if x.phase=='all' else .001*.75**(x.epoch-1)):.7f}",
                f"{x.training_loss:.6f}",
                "—" if pd.isna(x.validation_loss) else f"{x.validation_loss:.6f}",
            ]
            for x in hist.itertuples()
        ],
    )
    p(
        "AdamW used seed 42, weight decay 0.0001 and gradient norm clipping at 2. Data blocks held up to 256 rows before partition filtering. The learning rate fell by 25% after each selection epoch."
    )
    p(
        f"Epoch {epoch} had the lowest validation loss ({summary['validation_loss']:.6f}). The test loss was {summary['test_loss']:.6f}. Epoch {int(hist.epoch.iloc[-1])} resumed the same model and optimizer on the full collection. Its training loss covers a different population, with no remaining validation set."
    )

    page("Results by data source", "Held-out evaluation")
    p(
        "Each row describes one source within the shared model. Counts show distinct labeled SMILES in each partition. A string may contribute to several sources. Use the partition totals on page 2 for the number of unique rows."
    )
    table(
        "benchmark_rows",
        ["Source", "Tasks", "Train", "Valid.", "Test", "AUC", "AP", "R²"],
        [1.29, 0.55, 0.83, 0.77, 0.75, 0.77, 0.77, 0.77],
        [
            [
                x.dataset,
                str(x.tasks),
                count(x.train),
                count(x.validation),
                count(x.test),
                score(x.macro_roc_auc),
                score(x.macro_average_precision),
                score(x.macro_r2),
            ]
            for x in b.itertuples()
        ],
    )
    h("How to read the columns")
    p(
        "The Tasks column counts distinct supervised targets. AUC and AP are mean binary ROC-AUC and average precision. R² measures regression fit. Each summary averages its available targets equally. A dash means the measure does not apply. Errors in different physical units remain separate on pages 10–12."
    )
    p(
        f"BACE has one binary class and one continuous pIC50 target. HIV has a binary target and a three-class category. The latter achieved {acc:.2%} accuracy. Page 9 breaks down the result by class. FreeSolv contains both calculated and experimental values."
    )
    h("Why the mean depends on the question")
    p(
        f"Weighting each of the {len(binary)} binary targets equally gives ROC-AUC {binary.roc_auc.mean():.4f}. Giving each of the {b.macro_roc_auc.count()} sources with binary labels equal weight gives {b.macro_roc_auc.mean():.4f}. SIDER supplies 27 targets and therefore accounts for more than half the weight in the first calculation."
    )
    doc.note(
        "The source table uses FreeSolv for SAMPL and Lipophilicity for Lipo. Endpoint tables retain the input column identifiers."
    )

    page("Binary classification", "Classification results")
    p(
        "ROC-AUC measures how often a positive example ranks above a negative one, giving half credit for ties. A value of 0.5 indicates chance ranking. Average precision (AP) summarizes precision as recall increases. The positive fraction helps put AP in context."
    )

    def classification(name, data):
        table(
            name,
            ["Target", "Test", "Positive", "Rate", "AUC", "AP"],
            [2.46, 0.82, 0.81, 0.79, 0.81, 0.81],
            [
                [
                    x.target,
                    count(x.test),
                    count(int(x.positives)),
                    f"{x.prevalence:.1%}",
                    score(x.roc_auc),
                    score(x.average_precision),
                ]
                for x in data.itertuples()
            ],
        )

    h("Individual assays and ClinTox")
    classification("binary", binary[~binary.dataset.isin(["SIDER", "Tox21"])])
    p(
        "Both ClinTox targets reached 1.0000 AUC on the same 112 test molecules. CT_TOX had only 14 positives. The result describes ranking on this split and gives limited evidence about performance on new samples."
    )
    h("Tox21 assays")
    tox = binary[binary.dataset == "Tox21"]
    classification("tox21", tox)
    p(
        f"Tox21 supplied {tox.test.sum():,} observed labels on {int(b.loc[b.dataset=='Tox21','test'].item())} test rows. Each assay uses its own observed labels. AUC ranged from {tox.roc_auc.min():.4f} for NR-ER to {tox.roc_auc.max():.4f} for SR-MMP."
    )

    page("SIDER adverse event categories", "Classification results")
    sider = binary[binary.dataset == "SIDER"]
    p(
        f"All 27 categories use the same {int(sider.test.iloc[0])} test rows. Mean ROC-AUC was {sider.roc_auc.mean():.4f} and mean AP was {sider.average_precision.mean():.4f}. The table omits the common SIDER_ prefix. The CSV preserves the full names."
    )
    table(
        "sider",
        ["Category", "Positive", "AUC", "AP"],
        [4.17, 0.79, 0.77, 0.77],
        [
            [
                x.target.removeprefix("SIDER_"),
                str(int(x.positives)),
                score(x.roc_auc),
                score(x.average_precision),
            ]
            for x in sider.itertuples()
        ],
    )
    h("Where the aggregate hides weak results")
    p(
        "Two categories had AUC below 0.5. These were vascular disorders and the category covering general disorders and administration site conditions. The latter had high AP with 80 positives among 90 labels. Product issues had only one positive, so the rank of that single row determines its AP."
    )

    page("HIV activity and class imbalance", "Classification results")
    total = int(conf.support.sum())
    right = round(total * acc)
    p(
        "HIV_active is a binary target. HIV_activity_category assigns one of the three source codes CI, CM or CA. These two labels describe related outcomes. The category prediction uses the largest of three softmax probabilities."
    )
    h("HIV_activity_category confusion matrix")
    table(
        "confusion",
        ["Actual", "Pred. CI", "Pred. CM", "Pred. CA", "Total", "Recall"],
        [0.97, 1.10, 1.13, 1.13, 1.03, 1.14],
        [
            [
                x.actual,
                count(x.predicted_CI),
                count(x.predicted_CM),
                count(x.predicted_CA),
                count(x.support),
                f"{x.recall:.2%}",
            ]
            for x in conf.itertuples()
        ],
    )
    p(
        "Rows show the recorded category. Columns show the predicted category. Recall is the proportion of rows in each true class that the model classified correctly."
    )
    h("Worked example")
    p(
        f"The diagonal contains {right:,} correct predictions out of {total:,}. Overall accuracy is {right:,} / {total:,} = {acc:.2%}. The model identified only 1 of 116 CM cases and 2 of 64 CA cases."
    )
    doc.note("Balanced accuracy = (recall for CI + recall for CM + recall for CA) / 3")
    p(
        f"Giving each class equal weight yields ({conf.recall[0]:.2%} + {conf.recall[1]:.2%} + {conf.recall[2]:.2%}) / 3 = {balanced:.2%}. Calculations use the unrounded class recalls."
    )
    table(
        "majority",
        ["Prediction rule", "Accuracy", "Balanced accuracy"],
        [3.1, 1.4, 2],
        [
            [
                f"Always predict {majority.actual}",
                f"{majority.support/total:.2%}",
                "33.33%",
            ],
            ["Unified model", f"{acc:.2%}", f"{balanced:.2%}"],
        ],
    )
    p(
        f"CI was the most frequent training class. Always predicting CI would have classified {majority.support:,} test records correctly. The model gained only {right-int(majority.support)} correct classifications overall. The aggregate accuracy gives a misleading impression of its ability to distinguish all three classes."
    )
    h("Binary ranking is a separate question")
    hiv = t.loc["HIV_active"]
    p(
        f"The binary task had {int(hiv.positives)} positives among {hiv.test:,} test rows ({hiv.prevalence:.2%}). It reached AUC {hiv.roc_auc:.4f} and AP {hiv.average_precision:.4f}. These ranking scores do not specify a classification threshold. Selecting a threshold requires a validation set and a clear cost for each kind of error."
    )

    def regression(name, data):
        table(
            name,
            ["Target", "Test", "RMSE", "MAE", "R²"],
            [2.28, 0.86, 1.2, 1.16, 1.0],
            [
                [x.target, count(x.test), score(x.rmse), score(x.mae), score(x.r2)]
                for x in data.itertuples()
            ],
        )

    page("Regression in original units", "Regression results")
    p(
        "Mean absolute error (MAE) averages the size of the errors. Root mean squared error (RMSE) gives large errors more weight. Lower values indicate better predictions on the same target."
    )
    regression("properties", reg[~reg.dataset.isin(["QM8", "QM9"])])
    p(
        "R² is one minus the ratio of squared prediction error to squared deviations from the test mean. A value of 1 indicates a perfect fit. Zero matches the error from always predicting the test mean. A negative value would indicate a larger error."
    )
    h("ESOL solubility")
    fig(
        "esol",
        "Dashed lines mark perfect agreement on the left and zero prediction error on the right.",
    )
    p(
        f"Of the {len(esol)} test rows, {(esol.residual.abs() <= 1).sum()} were within one logS unit of the observation. Mean signed error was {esol.residual.mean():.3f} and the largest absolute error was {esol.residual.abs().max():.3f}. The negative mean indicates a slight tendency to underpredict on this split."
    )
    h("Two FreeSolv quantities")
    p(
        "SAMPL_expt measures agreement with experiments. SAMPL_calc measures agreement with calculated values on the same 11 molecules."
    )

    page("QM8 electronic properties", "Regression results")
    q8 = reg[reg.dataset == "QM8"]
    p(
        "Each PBE0 column with suffix _2 exactly matched its original. Each pair contributes one loss and one result. Inference returns both names. All twelve targets share the same test set."
    )
    regression("qm8", q8)
    h("Excitation energy and oscillator strength")
    fig(
        "qm8_r2",
        "Horizontal bars show R² for each property and method. E1 and E2 denote energies. The f1 and f2 rows describe oscillator strengths.",
    )
    p(
        f"The six energy targets averaged R² of {q8[q8.target.str.startswith('QM8_E')].r2.mean():.4f}. The six oscillator strengths averaged {q8[q8.target.str.startswith('QM8_f')].r2.mean():.4f}. The model explains much less of the variation in oscillator strength. A single QM8 score would hide this gap."
    )
    page("QM9 molecular properties", "Regression results")
    q9 = reg[reg.dataset == "QM9"]
    p(
        "The 19 QM9 targets have different scales. Compare errors within a row, and use R² to examine relative fit across properties. QM9_r2 names a target in the input file. The last column reports the R² statistic for each target."
    )
    regression("quantum_rows", q9)
    h("Interpreting the spread")
    p(
        f"Median R² across these targets was {q9.r2.median():.4f}. QM9_zpve had the highest value ({t.at['QM9_zpve','r2']:.4f}). QM9_A had the lowest ({t.at['QM9_A','r2']:.4f}). The large RMSE for QM9_r2 reflects its own scale and cannot be compared directly with the RMSE for an orbital energy."
    )
    h("Special handling for QM9_A")
    p(
        "The decoder first restores the training scale of log(1 + A), then applies the exponential and subtracts one. The table uses the original A scale. A controlled comparison on the same split would be needed to measure the effect of the transformation."
    )

    page("Reproducing the results", "Technical guide")
    p(
        "Run commands from the repository root in a Python 3.12 environment. The project README gives the CPU PyTorch installation command and the pinned dependencies. The combined CSVs, feature caches and checkpoints are local assets."
    )
    h("1. Prepare and train")
    doc.code("python -m unified.run")
    p(
        "Place classification_combined.csv and regression_combined.csv under dataset/. The pipeline checks the input blocks, prepares molecular features, validates the model, trains when the final checkpoint is absent, verifies predictions and exports the bundle. The first run downloads the pinned ChemBERTa assets."
    )
    p(
        "Existing caches and completed weights are reused. For a fresh experiment, use a separate working copy with the same source files and an empty runs/unified directory. Retain the original run for audit."
    )
    h("2. Check the saved evaluation and rebuild the tables")
    doc.code("python -m unified.verify\npython -m unified.export\npython publish.py")
    p(
        f"The verifier compares input hashes, row assignments, scaffold isolation, label arrays, predictions, gate weights and endpoint metrics. It replayed {verify['checked_test_rows']:,} held-out rows and checked {verify['fresh_inference_rows']} fresh inputs against cached features. The report build also needs python-docx and a LaTeX installation with latexmk."
    )
    h("3. Predict with the final checkpoint")
    doc.code(
        "python -m unified.predict CCO 'c1ccccc1' --output predictions.csv\npython -m unified.predict CCO --draws 30 --output spread.csv"
    )
    p(
        "Each output row retains the input order. Binary columns hold probabilities. Regression columns use original units. The category has three probabilities and a class code. Invalid inputs have blank predictions. The geometry status identifies unavailable or approximate coordinates."
    )
    h("Interpreting the optional spread")
    p(
        "Repeated draws activate dropout in the residual prediction layer. The output contains a mean and a sample standard deviation in columns ending in _sd. This measures variation under dropout in one network. No independent ensemble or calibrated interval was evaluated."
    )

    page("Evidence and limits", "Technical guide")
    h("Where to verify a result")
    table(
        "files",
        ["Project path", "What it records"],
        [2.98, 3.52],
        [
            [
                "outputs/benchmark_results.csv",
                "Counts, scores and mean gates by source",
            ],
            ["outputs/endpoint_results.csv", "All targets, test support and scores"],
            ["outputs/partition_audit.csv", "Unique rows, labels and scaffolds"],
            ["outputs/data_audit.csv", "Coverage and geometry by source"],
            ["outputs/label_audit.csv", "Observed and missing labels by split"],
            ["outputs/hiv_confusion.csv", "Actual and predicted category counts"],
            ["outputs/esol_predictions.csv", "Individual holdout errors for ESOL"],
            ["outputs/unified/history.csv", "Loss and coverage for every epoch"],
            ["outputs/unified/summary.json", "Schema, aliases and run settings"],
            ["outputs/unified/verification.json", "Replay checks and geometry status"],
            ["outputs/source_manifest.csv", "Combined input digests"],
            ["outputs/model_manifest.csv", "Digests for both training stages"],
            [
                "runs/unified/test_predictions.npz",
                "Row IDs, labels, scores and gate values",
            ],
            ["runs/unified/selected.pt", "State used for the reported evaluation"],
            ["runs/unified/TriBioNode_unified.pt", "Final model for offline inference"],
        ],
        left=2,
    )
    h("How much confidence to place in the results")
    p(
        "The study measures one training seed and one scaffold split. Small test sets and rare classes make several estimates unstable. Related labels can describe the same records. The source rows and endpoints therefore cannot be treated as independent repetitions of the experiment."
    )
    p(
        "The historical models under baselines/ used different partitions. Their ESOL ablations, calibration intervals and QM9 sensitivity results apply only to those runs. A fair comparison requires the same global split, eligible labels and evaluation rules for every model."
    )
    h("Priorities for further validation")
    p(
        "Use new molecules to evaluate the full-data checkpoint. Repeat scaffold splits and training seeds to quantify variability. Check minority-class recall and probability calibration, then compare matched versions with each view removed. Examine whether geometry convergence changes errors within the same target."
    )
    doc.save()


if __name__ == "__main__":
    build()

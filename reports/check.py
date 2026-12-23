"""Compare the published Word and PDF tables with the unified metrics."""

from pathlib import Path
import subprocess
import unicodedata
import pandas as pd
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def check():
    path = ROOT / "reports/TriBioNode_Unified_Report"
    doc = Document(path.with_suffix(".docx"))
    text = subprocess.check_output(
        ["pdftotext", "-layout", path.with_suffix(".pdf"), "-"], text=True
    )
    if len(text.rstrip().split("\f")) != 14:
        raise ValueError("Check report pagination and reading guide")
    pdf = {norm(line) for line in text.splitlines()}
    word = {
        norm(" ".join(c.text for c in row.cells))
        for table in doc.tables
        for row in table.rows
    }
    both = pdf & word

    def match(*fields):
        key = norm(" ".join(map(str, fields)))
        if key not in both:
            raise ValueError(
                f"Review row {key!r} (Word={key in word}, PDF={key in pdf})"
            )

    scores = pd.read_csv(OUT / "unified/metrics.csv")
    for x in scores.itertuples():
        if x.kind == "binary":
            values = [
                int(x.positives),
                f"{x.roc_auc:.4f}",
                f"{x.average_precision:.4f}",
            ]
            if x.target.startswith("SIDER_"):
                match(x.target[6:], *values)
            else:
                match(
                    x.target,
                    f"{x.test:,}",
                    f"{values[0]:,}",
                    f"{x.positives/x.test:.1%}",
                    *values[1:],
                )
        elif x.kind == "regression":
            match(
                x.target, f"{x.test:,}", f"{x.rmse:.4f}", f"{x.mae:.4f}", f"{x.r2:.4f}"
            )
        else:
            conf = pd.read_csv(OUT / "hiv_confusion.csv")
            for row in conf.itertuples():
                match(row.actual, *[f"{n:,}" for n in row[2:6]], f"{row.recall:.2%}")
            match("Unified model", f"{x.accuracy:.2%}", f"{conf.recall.mean():.2%}")
    groups = pd.read_csv(OUT / "benchmark_results.csv")
    endpoints = pd.read_csv(OUT / "endpoint_results.csv")
    pd.testing.assert_frame_equal(scores, endpoints[scores.columns], check_dtype=False)
    for g in groups.itertuples():
        tasks = endpoints[endpoints.dataset == g.dataset]
        values = tasks[["roc_auc", "average_precision", "r2"]].mean()
        match(
            g.dataset,
            len(tasks),
            f"{g.train:,}",
            f"{g.validation:,}",
            f"{g.test:,}",
            *["—" if pd.isna(v) else f"{v:.4f}" for v in values],
        )
    print(
        f"Word and PDF match {len(groups)} source summaries and {len(scores)} targets."
    )


if __name__ == "__main__":
    check()

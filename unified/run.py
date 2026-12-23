"""Restartable, single-model command-line workflow."""

import argparse, subprocess, sys, os
from .data import BASE, ROOT


def execute(module, *args):
    subprocess.run(
        [sys.executable, "-u", "-m", "unified." + module, *args],
        cwd=BASE,
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", default="5")
    args = parser.parse_args()
    for step in ["data", "geometry", "graph", "language"]:
        execute(step, *(["--jobs", args.jobs] if step == "geometry" else []))
    execute("test_model")
    if not (ROOT / "TriBioNode_unified.pt").exists():
        execute("train")
    execute("verify")
    execute("export")

"""DB4HLS regression and validity classification using the UCLA GNN-DSE default model architecture."""

import argparse
from pathlib import Path

from gnn.data import DEFAULT_SQL, DEFAULT_TARGETS, ROOT, TARGETS


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return n


def nonnegative(text):
    if int(text) < 0:
        raise argparse.ArgumentTypeError("Use zero or a positive integer.")
    return int(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    prep = cmds.add_parser("prepare", help="Verify the SQL, join results and cache compact inputs")
    train = cmds.add_parser("train", help="Train a new regression model")
    resume = cmds.add_parser("resume", help="Continue from the last completed epoch")
    ev = cmds.add_parser("evaluate", help="Recreate test metrics and predictions from best.pt")
    pred = cmds.add_parser("predict", help="Predict raw values (or validity) for one design")
    pipe = cmds.add_parser(
        "pipeline", help="Classify held-out designs, then run the regressor on those predicted valid"
    )
    for cmd in (prep, train, resume, ev, pred, pipe):
        cmd.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    for cmd in (train, resume, ev, pred, pipe):
        cmd.add_argument("--run-dir", type=Path, default=ROOT / "runs/full")
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        cmd.add_argument("--threads", type=positive, default=4 if cmd in (train, pred) else None)
    train.add_argument(
        "--task",
        choices=("regression", "class"),
        default="regression",
        help="regression: predict QoR of successful designs; class: predict valid (synthesis succeeds) vs invalid",
    )
    train.add_argument(
        "--targets", choices=TARGETS, nargs="+", help=f"Regression targets (default {' '.join(DEFAULT_TARGETS)})"
    )
    train.add_argument(
        "--class-weights",
        choices=("none", "balanced"),
        default="none",
        help="Classification only: 'none' as upstream, or weight classes inversely to their frequency",
    )
    train.add_argument("--epochs", type=positive, default=30)
    train.add_argument("--seed", type=nonnegative, default=100)
    train.add_argument("--batch-size", type=positive, default=64)
    train.add_argument(
        "--max-nodes",
        type=nonnegative,
        default=4096,
        help="Soft node budget per batch, 0 for only a graph-count limit",
    )
    train.add_argument("--spaces", type=int, nargs="+", help="Optional DB4HLS configuration-space IDs")
    train.add_argument("--splits", type=Path, help="Existing ANN row IDs/hashes and split names")
    resume.add_argument(
        "--epochs", type=positive, required=True, help="Desired TOTAL, including completed epochs"
    )
    sel = pred.add_mutually_exclusive_group(required=True)
    sel.add_argument("--id", type=int, help="DB4HLS id_implementation")
    sel.add_argument("--tcl", type=Path, help="Plain DB4HLS design directive script")
    pred.add_argument("--space", type=int, help="Configuration space of a supplied Tcl script")
    pipe.add_argument("--class-run-dir", type=Path, required=True, help="Trained classification run")
    pipe.add_argument("--threshold", type=float, default=0.5, help="Keep a design when P(valid) >= this")
    pipe.add_argument("--out-dir", type=Path, help="Default: <class-run-dir>/pipeline")
    a = p.parse_args()
    if a.command == "prepare":
        import json

        from gnn.data import prepare

        _, audit = prepare(a.sql)
        print(json.dumps(audit, indent=2))
    else:
        from gnn import experiment

        if a.command == "train":
            experiment.train(a)
        elif a.command == "predict":
            experiment.predict_one(a)
        elif a.command == "pipeline":
            experiment.pipeline(a)
        else:
            experiment.existing_run(a)


if __name__ == "__main__":
    main()

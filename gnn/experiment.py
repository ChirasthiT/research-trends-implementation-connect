"""Train, checkpoint, evaluate and reuse the regression model and the validity classifier."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch_geometric

from .data import (
    CATEGORY_IDS,
    CLASS_NAMES,
    DEFAULT_TARGETS,
    DUMP_SHA256,
    GRAPH_FILE,
    TARGETS,
    UNITS,
    encode_script,
    prepare,
    prepare_class,
    read_templates,
    sha256,
    transform,
)
from .graphs import Graphs, fit_vocab
from .model import Regressor, sum_rmse
from .splits import extend_parts, from_manifest, overlap_counts, random_parts, write_splits


def configure(seed, threads, device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was selected but this PyTorch installation cannot use it.")
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.device(device)


def atomic_file(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_file(
        path,
        lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"),
    )


def csv_table(path, fields, rows):
    def write(temp):
        with temp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    atomic_file(path, write)


def save(checkpoint, path):
    atomic_file(path, lambda p: torch.save(checkpoint, p))


def load_checkpoint(path):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    if cp["graphs_sha256"] != sha256(GRAPH_FILE) or cp["dump_sha256"] != DUMP_SHA256:
        raise ValueError("Checkpoint and bundled input assets have different fingerprints.")
    return cp


def task_of(cfg):
    # Runs created before classification support have no task entry.
    return cfg.get("task", "regression")


def load_data(task, sql):
    return prepare_class(sql) if task == "class" else prepare(sql)


def components(cp, templates, device):
    graph = Graphs(templates, cp["vocab"])
    model = Regressor(graph.width, cp["targets"], 2 if task_of(cp) == "class" else 1).to(device)
    model.load_state_dict(cp["model"])
    return graph, model


def raw_targets(data, targets):
    return data["labels"][:, [TARGETS.index(k) for k in targets]]


@torch.inference_mode()
def predict_scaled(model, graphs, data, rows, cfg, device):
    model.eval()
    predictions = []
    for batch in graphs.batches(rows, data["spaces"], cfg["batch_size"], cfg["max_nodes"]):
        predictions.append(model(graphs.batch(batch, data, device)).cpu().numpy())
    return np.concatenate(predictions)


def metrics(y, p, targets):
    for j, k in enumerate(targets):
        true, pred = y[:, j], p[:, j]
        diff = pred - true
        sse = float(np.dot(diff, diff))
        mu = true - true.mean()
        sst = float(np.dot(mu, mu))
        if not np.isfinite(sse):
            raise FloatingPointError(f"Metric overflow for {k}")
        mse = sse / len(true)
        # A constant target or one-row test group has no defined R².
        r2 = 1.0 - sse / sst if len(true) > 1 and np.any(true != true[0]) and sst > 0 else ""
        yield [k, UNITS[k], len(true), float(np.mean(np.abs(diff))), mse, mse**0.5, r2]


def results(run, cfg, data, templates, test, graphs, model, device):
    targets = cfg["targets"]
    print(f"Evaluating {len(test):,} held-out designs ...", flush=True)
    pred = transform(predict_scaled(model, graphs, data, test, cfg, device), targets, inverse=True)
    truth = raw_targets(data, targets)[test]

    def prediction_rows():
        for row, i in enumerate(test):
            sid = int(data["spaces"][i])
            yield [
                int(data["ids"][i]),
                data["hashes"][i].decode(),
                sid,
                templates[sid]["top"],
                *[v for j in range(len(targets)) for v in (truth[row, j], pred[row, j])],
            ]

    keys = ["id_implementation", "hash_configuration", "id_configuration_space", "top_module"]
    cols = ["target", "unit", "n", "MAE", "MSE", "RMSE", "R2"]
    csv_table(
        run / "test_predictions.csv",
        keys + [k for t in targets for k in (f"true_{t}", f"pred_{t}")],
        prediction_rows(),
    )
    csv_table(run / "test_metrics.csv", cols, metrics(truth, pred, targets))

    def space_metrics():
        for sid in np.unique(data["spaces"][test]):
            selected = data["spaces"][test] == sid
            for vals in metrics(truth[selected], pred[selected], targets):
                yield [sid, templates[int(sid)]["top"], *vals]

    csv_table(
        run / "test_metrics_by_space.csv",
        ["id_configuration_space", "top_module", *cols],
        space_metrics(),
    )


def train_epochs(run, cfg, data, templates, parts, graphs, model, opt, history, best, epochs, device):
    targets = cfg["targets"]
    scaled = torch.from_numpy(transform(raw_targets(data, targets), targets).astype(np.float32))
    common = {k: cfg[k] for k in ("targets", "vocab", "dump_sha256", "graphs_sha256", "splits_sha256")}
    tval = scaled[parts["val"]].numpy().astype(np.float64)
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        model.train()
        total, seen = 0.0, 0
        for step, rows in enumerate(
            graphs.batches(parts["train"], data["spaces"], cfg["batch_size"], cfg["max_nodes"]), 1
        ):
            batch = graphs.batch(rows, data, device)
            opt.zero_grad(set_to_none=True)
            loss = sum_rmse(model(batch), scaled[rows].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step}.")
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
            if step % 200 == 0:
                print(f"  epoch {epoch} | {seen:,}/{len(parts['train']):,} training designs", flush=True)
        print(f"Validating on {len(parts['val']):,} designs ...", flush=True)
        pv = predict_scaled(model, graphs, data, parts["val"], cfg, device).astype(np.float64)
        val_loss = float(np.sqrt(np.square(pv - tval).mean(axis=0)).sum())
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Validation loss is non-finite at epoch {epoch}.")
        current = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        improved = best is None or val_loss < best["validation_sum_rmse"]
        if improved:
            best = {**common, "epoch": epoch, "validation_sum_rmse": val_loss, "model": current}
        seconds = time.monotonic() - start
        history.append([epoch, total / seen, val_loss, seconds])
        # The last checkpoint contains all state required to reconstruct the best
        # checkpoint and history even after interruption between atomic replacements.
        state = {
            **common,
            "epoch": epoch,
            "model": current,
            "optimizer": opt.state_dict(),
            "best": best,
            "history": history,
        }
        save(state, run / "last.pt")
        if improved:
            save(best, run / "best.pt")
        csv_table(run / "history.csv", HISTORY_FIELDS["regression"], history)
        print(
            f"Epoch {epoch}/{epochs} | train {total / seen:.5g} | validation {val_loss:.5g} | {seconds:.1f}s",
            flush=True,
        )
    # Only the validation-selected weights are evaluated on the test set.
    model.load_state_dict(best["model"])
    results(run, cfg, data, templates, parts["test"], graphs, model, device)
    print(
        f"Tested epoch {best['epoch']} on {len(parts['test']):,} held-out designs. Outputs: {run}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Classification (upstream GNN-DSE task 'class'): is a design valid, i.e. does
# its HLS run finish with results (1), or does it fail or time out (0)?
# ---------------------------------------------------------------------------

HISTORY_FIELDS = {
    "regression": ["epoch", "train_batch_sum_rmse", "val_sum_rmse", "seconds"],
    "class": [
        "epoch",
        "train_cross_entropy",
        "train_error_rate",
        "val_cross_entropy",
        "val_error_rate",
        "val_balanced_error_rate",
        "seconds",
    ],
}


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def cross_entropy_np(logits, y):
    z = np.asarray(logits, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    log_p = z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), y].mean())


def balanced_error(y, pred):
    recalls = [np.mean(pred[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(1.0 - np.mean(recalls))


def roc_auc(y, score):
    """Probability that a random valid design scores above a random invalid one (ties count half)."""
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if not pos or not neg:
        return ""
    order = np.argsort(score, kind="mergesort")
    _, inverse, counts = np.unique(score[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(score))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def confusion(y, pred):
    return np.array([[int(np.sum((y == t) & (pred == p))) for p in (0, 1)] for t in (0, 1)])


def class_metrics(y, prob):
    """Rows of (metric, class, value): the quantities of sklearn's classification_report and more."""
    pred = (prob[:, 1] >= 0.5).astype(np.int64)
    cm = confusion(y, pred)
    n = len(y)
    rows = [
        ["n", "all", n],
        ["accuracy", "all", float(np.mean(pred == y))],
        ["error_rate", "all", float(np.mean(pred != y))],
        ["balanced_accuracy", "all", 1.0 - balanced_error(y, pred)],
        ["roc_auc", "all", roc_auc(y, prob[:, 1])],
        ["majority_class_accuracy", "all", float(max(np.mean(y == 0), np.mean(y == 1)))],
    ]
    f1s = []
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        predicted, actual = cm[:, c].sum(), cm[c, :].sum()
        precision = tp / predicted if predicted else ""
        recall = tp / actual if actual else ""
        f1 = 2 * tp / (predicted + actual) if predicted + actual else ""
        if f1 != "":
            f1s.append(f1)
        rows += [
            ["precision", name, float(precision) if precision != "" else ""],
            ["recall", name, float(recall) if recall != "" else ""],
            ["f1", name, float(f1) if f1 != "" else ""],
            ["support", name, int(actual)],
        ]
    rows.append(["macro_f1", "all", float(np.mean(f1s)) if f1s else ""])
    return rows, cm


def results_class(run, cfg, data, templates, test, graphs, model, device):
    print(f"Evaluating {len(test):,} held-out designs ...", flush=True)
    prob = softmax(predict_scaled(model, graphs, data, test, cfg, device))
    y = data["valid"][test]
    pred = (prob[:, 1] >= 0.5).astype(np.int64)

    def prediction_rows():
        for row, i in enumerate(test):
            sid = int(data["spaces"][i])
            yield [
                int(data["ids"][i]),
                data["hashes"][i].decode(),
                sid,
                templates[sid]["top"],
                int(data["exit_codes"][i]),
                CLASS_NAMES[y[row]],
                CLASS_NAMES[pred[row]],
                float(prob[row, 1]),
            ]

    csv_table(
        run / "test_predictions.csv",
        ["id_implementation", "hash_configuration", "id_configuration_space", "top_module",
         "hls_exit_value", "true_class", "pred_class", "prob_valid"],
        prediction_rows(),
    )
    rows, cm = class_metrics(y, prob)
    csv_table(run / "test_metrics.csv", ["metric", "class", "value"], rows)
    csv_table(
        run / "test_confusion_matrix.csv",
        ["true \\ predicted", *CLASS_NAMES],
        [[name, *cm[c]] for c, name in enumerate(CLASS_NAMES)],
    )

    def space_rows():
        spaces = data["spaces"][test]
        for sid in np.unique(spaces):
            sel = spaces == sid
            ys, ps = y[sel], pred[sel]
            m = confusion(ys, ps)
            ratio = lambda a, b: float(a / b) if b else ""
            yield [
                int(sid), templates[int(sid)]["top"], int(sel.sum()), int((ys == 0).sum()),
                float(np.mean(ys == ps)), ratio(m[0, 0], m[0].sum()), ratio(m[0, 0], m[:, 0].sum()),
                ratio(m[1, 1], m[1].sum()), roc_auc(ys, prob[sel, 1]),
            ]

    csv_table(
        run / "test_metrics_by_space.csv",
        ["id_configuration_space", "top_module", "n", "n_invalid", "accuracy",
         "recall_invalid", "precision_invalid", "recall_valid", "roc_auc"],
        space_rows(),
    )
    print("Confusion matrix (rows true, columns predicted; invalid, valid):")
    print(cm)
    print(", ".join(f"{m}{'' if c == 'all' else ' ' + c} {v:.4f}" for m, c, v in rows
                    if m in ("accuracy", "balanced_accuracy", "roc_auc", "macro_f1") and v != ""))


def train_epochs_class(run, cfg, data, templates, parts, graphs, model, opt, history, best, epochs, device):
    labels = torch.from_numpy(data["valid"].astype(np.int64))
    weight = None
    if cfg.get("class_weights", "none") == "balanced":
        counts = np.bincount(data["valid"][parts["train"]], minlength=2).astype(np.float64)
        weight = torch.tensor(len(parts["train"]) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32).to(device)
    # Upstream selects the classifier with the lowest validation error rate. With
    # balanced class weights, the balanced error rate is the matching criterion.
    select = "val_balanced_error_rate" if weight is not None else "val_error_rate"
    common = {"task": "class", **{k: cfg[k] for k in ("targets", "vocab", "dump_sha256", "graphs_sha256", "splits_sha256")}}
    yval = data["valid"][parts["val"]]
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        model.train()
        total, wrong, seen = 0.0, 0, 0
        for step, rows in enumerate(
            graphs.batches(parts["train"], data["spaces"], cfg["batch_size"], cfg["max_nodes"]), 1
        ):
            batch = graphs.batch(rows, data, device)
            y = labels[rows].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = torch.nn.functional.cross_entropy(logits, y, weight=weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step}.")
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(rows)
            wrong += int((logits.detach().argmax(1) != y).sum())
            seen += len(rows)
            if step % 200 == 0:
                print(f"  epoch {epoch} | {seen:,}/{len(parts['train']):,} training designs", flush=True)
        print(f"Validating on {len(parts['val']):,} designs ...", flush=True)
        lv = predict_scaled(model, graphs, data, parts["val"], cfg, device)
        pv = lv.argmax(1)
        val = {
            "val_cross_entropy": cross_entropy_np(lv, yval),
            "val_error_rate": float(np.mean(pv != yval)),
            "val_balanced_error_rate": balanced_error(yval, pv),
        }
        if not np.isfinite(val["val_cross_entropy"]):
            raise FloatingPointError(f"Validation loss is non-finite at epoch {epoch}.")
        current = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        key = (val[select], val["val_cross_entropy"])
        improved = best is None or key < (best[select], best["val_cross_entropy"])
        if improved:
            best = {**common, "epoch": epoch, **val, "model": current}
        seconds = time.monotonic() - start
        history.append([epoch, total / seen, wrong / seen, *val.values(), seconds])
        state = {**common, "epoch": epoch, "model": current, "optimizer": opt.state_dict(),
                 "best": best, "history": history}
        save(state, run / "last.pt")
        if improved:
            save(best, run / "best.pt")
        csv_table(run / "history.csv", HISTORY_FIELDS["class"], history)
        print(
            f"Epoch {epoch}/{epochs} | train CE {total / seen:.4f} error {wrong / seen:.4f} | "
            f"val CE {val['val_cross_entropy']:.4f} error {val['val_error_rate']:.4f} "
            f"balanced error {val['val_balanced_error_rate']:.4f} | {seconds:.1f}s",
            flush=True,
        )
    model.load_state_dict(best["model"])
    results_class(run, cfg, data, templates, parts["test"], graphs, model, device)
    print(f"Tested epoch {best['epoch']} on {len(parts['test']):,} held-out designs. Outputs: {run}", flush=True)


EPOCHS = {"regression": train_epochs, "class": train_epochs_class}


def train(args):
    task = args.task
    if task == "class":
        if args.targets:
            raise ValueError("--targets applies to regression. The classifier predicts invalid/valid.")
        args.targets = ["valid"]
    else:
        if args.class_weights != "none":
            raise ValueError("--class-weights applies to --task class.")
        args.targets = args.targets or list(DEFAULT_TARGETS)
    data, audit = load_data(task, args.sql)
    templates = read_templates()
    device = configure(args.seed, args.threads, args.device)
    if args.splits and args.spaces:
        raise ValueError(
            "Select the cohort with the manifest or --spaces; use a manifest containing the desired cohort."
        )
    if len(set(args.targets)) != len(args.targets):
        raise ValueError("Target names must be unique.")
    # Classification rows = the regression rows (same indices) + failed rows.
    n_ok = data["n_success"] if task == "class" else len(data["ids"])
    failed = np.arange(n_ok, len(data["ids"]))
    if args.splits:
        parts = from_manifest(args.splits, data, args.seed)
        listed = np.concatenate(list(parts.values()))
        if task == "class" and not np.any(listed >= n_ok):
            # A regression/ANN manifest lists only successful designs: add the failed
            # designs of the same spaces, following their equivalent configurations.
            failed = failed[np.isin(data["spaces"][failed], np.unique(data["spaces"][listed]))]
            parts = extend_parts(parts, data, failed, args.seed)
    else:
        indices = np.arange(n_ok)
        if args.spaces:
            missing = set(args.spaces) - set(templates)
            if missing:
                raise ValueError(f"Unknown configuration spaces {sorted(missing)}")
            indices = indices[np.isin(data["spaces"][indices], args.spaces)]
            failed = failed[np.isin(data["spaces"][failed], args.spaces)]
        # The successful rows get exactly the regression split for this seed,
        # so a regression run's test designs remain classifier test designs.
        parts = random_parts(indices, data["groups"], args.seed)
        if task == "class":
            parts = extend_parts(parts, data, failed, args.seed)
    overlap = overlap_counts(parts, data["groups"])
    if any(overlap.values()):
        print(f"Supplied partitions retained. Equivalent design overlap: {overlap}", flush=True)
    run = args.run_dir
    if run.exists() and any(run.iterdir()):
        raise ValueError(
            f"{run} contains files. Use 'resume' to continue it, or specify a new --run-dir."
        )
    run.mkdir(parents=True, exist_ok=True)
    atomic_file(run / "splits.csv", lambda p: write_splits(p, parts, data, templates))
    vocab = fit_vocab(templates, data, parts["train"])
    graphs = Graphs(templates, vocab)
    cfg = {
        "task": task,
        "seed": args.seed,
        "targets": list(args.targets),
        "spaces": args.spaces,
        "split_source": str(args.splits) if args.splits else "grouped 70/15/15",
        **(
            {
                "class_weights": args.class_weights,
                "class_rows": {
                    k: {"invalid": int((data["valid"][v] == 0).sum()), "valid": int(data["valid"][v].sum())}
                    for k, v in parts.items()
                },
            }
            if task == "class"
            else {}
        ),
        "rows": {k: len(v) for k, v in parts.items()},
        "split_overlap": overlap,
        "epochs_requested": args.epochs,
        "threads": args.threads,
        "device": str(device),
        "batch_size": args.batch_size,
        "max_nodes": args.max_nodes,
        "learning_rate": 0.001,
        "optimizer": "Adam",
        "gnn_dse_commit": "8844e5b4a4828ed4eff073164657c94ddd7ab866",
        "graph_features": graphs.width,
        "vocab": vocab,
        "dump_sha256": DUMP_SHA256,
        "graphs_sha256": audit["graphs_sha256"],
        "splits_sha256": sha256(run / "splits.csv"),
        "environment": {
            "torch": str(torch.__version__),
            "torch_geometric": torch_geometric.__version__,
            "python": platform.python_version(),
            "platform": platform.system(),
            "numpy": np.__version__,
        },
    }
    write_json(run / "run.json", cfg)
    write_json(run / "dataset_audit.json", audit)
    model = Regressor(graphs.width, args.targets, 2 if task == "class" else 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    print(
        f"Task {task} | device {device} | rows {cfg['rows']} | features {graphs.width} | {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    if task == "class":
        print(f"Class counts (invalid/valid): {cfg['class_rows']}", flush=True)
    EPOCHS[task](run, cfg, data, templates, parts, graphs, model, opt, [], None, args.epochs, device)


def existing_run(args):
    run = args.run_dir
    cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))
    device = configure(cfg["seed"], args.threads or cfg["threads"], args.device)
    cp = load_checkpoint(run / ("last.pt" if args.command == "resume" else "best.pt"))
    if cp["splits_sha256"] != sha256(run / "splits.csv") or cp["splits_sha256"] != cfg["splits_sha256"]:
        raise ValueError("Split manifest differs from the saved run.")
    task = task_of(cfg)
    if task_of(cp) != task:
        raise ValueError("Checkpoint and run.json disagree on the task.")
    for key in ("targets", "vocab", "dump_sha256", "graphs_sha256"):
        if cfg[key] != cp[key]:
            raise ValueError(f"Checkpoint and run.json disagree on {key}.")
    data, _ = load_data(task, args.sql)
    templates = read_templates()
    parts = from_manifest(run / "splits.csv", data, cfg["seed"])
    graphs, model = components(cp, templates, device)
    if args.command == "evaluate":
        (results_class if task == "class" else results)(
            run, cfg, data, templates, parts["test"], graphs, model, device
        )
        print(f"Evaluated best epoch {cp['epoch']}. See {run / 'test_metrics.csv'}.")
        return
    if args.epochs < cp["epoch"]:
        raise ValueError(f"--epochs is the desired total and must be at least {cp['epoch']}.")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    opt.load_state_dict(cp["optimizer"])
    cfg["epochs_requested"] = args.epochs
    write_json(run / "run.json", cfg)
    save(cp["best"], run / "best.pt")
    csv_table(run / "history.csv", HISTORY_FIELDS[task], cp["history"])
    EPOCHS[task](
        run,
        cfg,
        data,
        templates,
        parts,
        graphs,
        model,
        opt,
        cp["history"],
        cp["best"],
        args.epochs,
        device,
    )


def predict_one(args):
    cp = load_checkpoint(args.run_dir / "best.pt")
    device = configure(100, args.threads, args.device)
    templates = read_templates()
    graphs, model = components(cp, templates, device)
    if args.tcl is not None:
        if args.space not in templates:
            raise ValueError("--tcl requires a valid --space.")
        slots = {tuple(b["site"]): i for i, b in enumerate(templates[args.space]["bindings"])}
        cats, values, knobs = encode_script(args.tcl.read_text(encoding="utf-8"), slots, CATEGORY_IDS)
        required = {key for key in slots if key[0] != "inline"}
        if not required.issubset(knobs):
            raise ValueError(f"Script is missing required directives: {sorted(required - set(knobs))}")
        data = {"spaces": [args.space], "cats": [cats], "values": [values]}
        idx = 0
    else:
        if args.space is not None:
            raise ValueError("--space applies to --tcl.")
        data, _ = load_data(task_of(cp), args.sql)
        loc = np.flatnonzero(data["ids"] == args.id)
        if len(loc) != 1:
            raise ValueError("No eligible implementation with this ID.")
        idx = int(loc[0])
    with torch.inference_mode():
        model.eval()
        y = model(graphs.batch([idx], data, device)).cpu().numpy()
    if task_of(cp) == "class":
        prob = softmax(y)[0]
        out = {"predicted_class": CLASS_NAMES[int(prob.argmax())], "probability_valid": float(prob[1])}
        if args.id is not None:
            out["actual_class"] = CLASS_NAMES[int(data["valid"][idx])]
        print(json.dumps(out, indent=2))
        return
    raw = transform(y, cp["targets"], inverse=True)[0]
    print(json.dumps(dict(zip(cp["targets"], map(float, raw))), indent=2))


def pipeline(args):
    """Upstream DSE order: the classifier prunes predicted-invalid designs, the regressor scores the rest.

    Uses the classifier run's test designs, so every design is unseen by the classifier.
    """
    crun, rrun = args.class_run_dir, args.run_dir
    ccfg = json.loads((crun / "run.json").read_text(encoding="utf-8"))
    rcfg = json.loads((rrun / "run.json").read_text(encoding="utf-8"))
    if task_of(ccfg) != "class" or task_of(rcfg) != "regression":
        raise ValueError("--class-run-dir needs a classification run and --run-dir a regression run.")
    device = configure(rcfg["seed"], args.threads or rcfg["threads"], args.device)
    ccp, rcp = load_checkpoint(crun / "best.pt"), load_checkpoint(rrun / "best.pt")
    data, _ = prepare_class(args.sql)
    templates = read_templates()
    test = from_manifest(crun / "splits.csv", data, ccfg["seed"])["test"]
    # Successful rows share indices with the regression data, so its manifest applies directly.
    rparts = from_manifest(rrun / "splits.csv", data, rcfg["seed"])
    seen = np.isin(test, np.concatenate([rparts["train"], rparts["val"]]))
    if seen.any():
        print(
            f"Warning: {int(seen.sum()):,} classifier test designs were used to train or select the "
            "regressor. They are excluded from the regression metrics.",
            flush=True,
        )
    cgraphs, cmodel = components(ccp, templates, device)
    rgraphs, rmodel = components(rcp, templates, device)
    print(f"Classifying {len(test):,} held-out designs ...", flush=True)
    prob = softmax(predict_scaled(cmodel, cgraphs, data, test, ccfg, device))
    keep = prob[:, 1] >= args.threshold
    y = data["valid"][test]
    targets = rcp["targets"]
    pred = np.full((len(test), len(targets)), np.nan)
    if keep.any():
        print(f"Predicting {len(targets)} targets for {int(keep.sum()):,} designs kept as valid ...", flush=True)
        pred[keep] = transform(
            predict_scaled(rmodel, rgraphs, data, test[keep], rcfg, device), targets, inverse=True
        )
    truth = raw_targets(data, targets)[test]
    out = args.out_dir or crun / "pipeline"
    out.mkdir(parents=True, exist_ok=True)

    def rows():
        for r, i in enumerate(test):
            sid = int(data["spaces"][i])
            vals = []
            for j in range(len(targets)):
                vals += ["" if np.isnan(truth[r, j]) else truth[r, j], "" if np.isnan(pred[r, j]) else pred[r, j]]
            yield [int(data["ids"][i]), data["hashes"][i].decode(), sid, templates[sid]["top"],
                   int(data["exit_codes"][i]), CLASS_NAMES[y[r]], float(prob[r, 1]),
                   "kept" if keep[r] else "pruned", *vals]

    csv_table(
        out / "pipeline_predictions.csv",
        ["id_implementation", "hash_configuration", "id_configuration_space", "top_module",
         "hls_exit_value", "true_class", "prob_valid", "decision",
         *[k for t in targets for k in (f"true_{t}", f"pred_{t}")]],
        rows(),
    )
    summary = [
        ["designs", len(test)],
        ["threshold_prob_valid", args.threshold],
        ["kept", int(keep.sum())],
        ["pruned", int((~keep).sum())],
        ["valid_kept", int((keep & (y == 1)).sum())],
        ["valid_wrongly_pruned", int((~keep & (y == 1)).sum())],
        ["invalid_correctly_pruned", int((~keep & (y == 0)).sum())],
        ["invalid_wrongly_kept", int((keep & (y == 0)).sum())],
    ]
    csv_table(out / "pipeline_summary.csv", ["quantity", "value"], summary)
    scored = keep & (y == 1) & ~seen
    csv_table(
        out / "pipeline_regression_metrics.csv",
        ["target", "unit", "n", "MAE", "MSE", "RMSE", "R2"],
        metrics(truth[scored], pred[scored], targets) if scored.any() else [],
    )
    for k, v in summary:
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    print(f"Regression scored on {int(scored.sum()):,} kept valid designs. Outputs: {out}", flush=True)

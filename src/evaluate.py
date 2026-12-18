"""Structuring-element studies, ablations, per-image metrics and failure analysis.

python src/evaluate.py tune   --data DIR      (development set only)
python src/evaluate.py report --data DIR --split dev
python src/evaluate.py report --data DIR --split test   (ONCE, after the team freezes)
"""
import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import standin as team  # noqa: E402
from run_pipeline import run_array  # noqa: E402

OUT = Path("experiments")
REFERENCE = {"pipeline": "C", "order": ["close", "fill", "open"],
             "close": ["rect", 17, 3], "open": ["rect", 5, 3], "filter": True,
             "min_area": 0.002, "max_area": 0.15, "min_aspect": 1.5, "max_aspect": 7.0,
             "min_extent": 0.45, "size_power": 0.0}


def load_set(data, split):
    """Load every image and its ground truth once."""
    items = []
    for name in team.split_names(data, split):
        gray, scale = team.load_gray(Path(data) / "ds/img" / name)
        items.append((name, gray, team.gt_mask(data, name, gray.shape, scale)))
    return items


def score(items, cfg):
    """Run cfg on all items; return one result row per image."""
    rows = []
    for name, gray, truth in items:
        box, stages, times = run_array(gray, cfg)
        pred = np.zeros_like(truth)
        if box:
            x, y, w, h = box
            pred[y:y + h, x:x + w] = 1
        rows.append({"file": name, "iou": team.iou(pred, truth), "box": box,
                     "ms": sum(times.values()), **{f"{k}_ms": v for k, v in times.items()}})
    return rows


def summary(rows):
    """Mean, std and detection rate (IoU >= 0.5)."""
    values = np.array([r["iou"] for r in rows])
    return {"mean_iou": round(float(values.mean()), 4),
            "std_iou": round(float(values.std()), 4),
            "rate_iou50": round(float((values >= 0.5).mean()), 4)}


def tune(items, author):
    """One-factor-at-a-time study from REFERENCE, then ablations."""
    studies = {
        "close_size": [("close", ["rect", w, 3]) for w in (9, 17, 25)],
        "close_height": [("close", ["rect", 17, h]) for h in (3, 5, 7)],
        "close_shape": [("close", [s, 17, 3]) for s in ("rect", "ellipse")],
        "open_size": [("open", ["rect", w, 3]) for w in (3, 5, 9)],
        "open_shape": [("open", [s, 5, 3]) for s in ("rect", "ellipse")],
        "abl_morphology": [("order", REFERENCE["order"]), ("order", [])],
        "abl_hole_fill": [("order", REFERENCE["order"]), ("order", ["close", "open"])],
        "abl_order": [("order", ["close", "open"]), ("order", ["open", "close"])],
        "abl_filter": [("filter", True), ("filter", False)],
    }
    runs = [("reference", "A", {**REFERENCE, "pipeline": "A"}),
            ("reference", "B", {**REFERENCE, "pipeline": "B"})]
    runs += [(name, "C", {**REFERENCE, key: value})
             for name, variants in studies.items() for key, value in variants]
    log, results = [], {}
    for i, (study, pipe, cfg) in enumerate(runs, 1):
        start = time.perf_counter()
        metrics = summary(score(items, cfg))
        results.setdefault(study, []).append((cfg, metrics))
        log.append({"run_id": i, "date": date.today(), "author": author, "pipeline": pipe,
                    "stage": "morphology/selection", "method": study,
                    "parameters": json.dumps(cfg), "seed": 42,
                    "time_s": round(time.perf_counter() - start, 2), **metrics})
        print(i, study, pipe, cfg["order"], cfg["close"], cfg["open"], cfg["filter"], metrics)
    final = dict(REFERENCE)
    for name, key in (("close_size", "close"), ("close_height", "close"),
                      ("close_shape", "close"), ("open_size", "open"), ("open_shape", "open")):
        position = {"close_size": 1, "close_height": 2, "open_size": 1}.get(name, 0)
        best = max(results[name], key=lambda r: r[1]["mean_iou"])[0][key]
        final[key] = list(final[key])
        final[key][position] = best[position]
    candidates = [final, REFERENCE] + [c for r in results.values() for c, m in r
                                       if c["pipeline"] == "C"]
    final = max(candidates, key=lambda c: summary(score(items, c))["mean_iou"])
    # Proposed fix for the commonest failure: stop small blobs winning the selection.
    trials = []
    for power in (0.0, 0.25, 0.5, 0.75):
        cfg = {**final, "size_power": power}
        start = time.perf_counter()
        metrics = summary(score(items, cfg))
        trials.append((metrics["mean_iou"], power))
        log.append({"run_id": len(log) + 1, "date": date.today(), "author": author,
                    "pipeline": "C", "stage": "selection", "method": "fix_size_power",
                    "parameters": json.dumps(cfg), "seed": 42,
                    "time_s": round(time.perf_counter() - start, 2), **metrics})
    final = {**final, "size_power": max(trials)[1]}
    Path("configs/final.json").write_text(json.dumps(final, indent=2))
    write_csv(OUT / "experiment_log.csv", log)
    print("FINAL", final, summary(score(items, final)))


def write_csv(path, rows):
    """Write a list of dicts to CSV."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def categorise(row, gray, truth, cfg):
    """Automatic first guess of why an image failed; confirm by looking at the figure."""
    if row["box"] is None:
        kind = "no_candidate"
    elif row["iou"] == 0:
        kind = "wrong_object"
    else:
        x, y, w, h = row["box"]
        kind = "box_too_big" if w * h > truth.sum() else "partial_plate"
    notes = []
    if gray.std() < 45:
        notes.append("low_contrast")
    if gray.mean() < 80:
        notes.append("dark")
    if truth.mean() < 0.01:
        notes.append("small_plate")
    if truth.mean() > cfg["max_area"]:
        notes.append("large_plate")
    return kind, "+".join(notes)


def show_stages(name, gray, truth, cfg, path):
    """Save every intermediate image with truth (red) and prediction (green)."""
    box, stages, _ = run_array(gray, cfg)
    final = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(truth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(final, contours, -1, (255, 0, 0), 3)
    if box:
        x, y, w, h = box
        cv2.rectangle(final, (x, y), (x + w, y + h), (0, 255, 0), 3)
    stages["result"] = final
    fig, axes = plt.subplots(1, len(stages), figsize=(3 * len(stages), 2.8))
    for ax, (title, img) in zip(axes, stages.items()):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def report(items, split, cfg):
    """Per-image table for all pipelines, timing, and the 20 worst cases of the final one."""
    for pipe in "ABC":
        rows = score(items, {**cfg, "pipeline": pipe})
        write_csv(OUT / f"per_image_{split}_{pipe}.csv", rows)
        best, worst = max(rows, key=lambda r: r["iou"]), min(rows, key=lambda r: r["iou"])
        print(pipe, summary(rows), "best", best["file"], round(best["iou"], 3),
              "worst", worst["file"], round(worst["iou"], 3))
        lookup = {name: (gray, truth) for name, gray, truth in items}
        failures = []
        for row in sorted(rows, key=lambda r: r["iou"])[:20]:
            kind, notes = categorise(row, *lookup[row["file"]], cfg)
            failures.append({"file": row["file"], "iou": round(row["iou"], 3),
                             "category": kind, "image_notes": notes})
        write_csv(OUT / f"failures_{split}_{pipe}.csv", failures)
        print("  failures:", {k: sum(f["category"] == k for f in failures)
                             for k in {f["category"] for f in failures}})
        if pipe == "C":
            folder = OUT / f"failures_{split}"
            folder.mkdir(exist_ok=True)
            for f in failures:
                show_stages(f["file"], *lookup[f["file"]], cfg, folder / f["file"])
            print("  mean ms:", {k: round(float(np.mean([r[k] for r in rows])), 2) for k in
                                 ("segmentation_ms", "morphology_ms", "selection_ms", "ms")})


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["tune", "report"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--author", default="morphology-engineer")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command == "tune":
        tune(load_set(args.data, "dev"), args.author)
    else:
        cfg = json.loads(Path("configs/final.json").read_text())
        report(load_set(args.data, args.split), args.split, cfg)


if __name__ == "__main__":
    main()

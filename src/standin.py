"""TEMPORARY stand-in for teammates' data.py / segmentation.py / metrics.py.

Replace these functions with imports from the team's modules. Not part of the
Morphology and Evaluation work package.
"""
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

WIDTH = 600


def load_gray(path):
    """Read as grayscale uint8 and resize to a fixed width."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    scale = WIDTH / img.shape[1]
    return cv2.resize(img, (WIDTH, round(img.shape[0] * scale))), scale


def gt_mask(data_dir, name, shape, scale):
    """0/1 mask of the ground-truth plate rectangles."""
    ann = json.loads((Path(data_dir) / "ds/ann" / f"{name}.json").read_text())
    mask = np.zeros(shape, np.uint8)
    for obj in ann["objects"]:
        (x1, y1), (x2, y2) = obj["points"]["exterior"]
        mask[int(y1 * scale):int(y2 * scale) + 1, int(x1 * scale):int(x2 * scale) + 1] = 1
    return mask


def iou(a, b):
    """Intersection over union of two 0/1 masks."""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def split_names(data_dir, split, split_file="data/split.csv"):
    """Use the team's split file; if missing, create a 70/30 split with seed 42."""
    path = Path(split_file)
    if not path.exists():
        names = sorted(p.name for p in (Path(data_dir) / "ds/img").iterdir())
        random.Random(42).shuffle(names)
        cut = round(0.7 * len(names))
        rows = [(n, "dev" if i < cut else "test") for i, n in enumerate(names)]
        with path.open("w", newline="") as f:
            csv.writer(f).writerows([("file", "split"), *rows])
    with path.open() as f:
        return [r["file"] for r in csv.DictReader(f) if r["split"] == split]


def binary_stages(gray, pipeline):
    """Return (stages, binary 0/1, edge map 0/1) for pipeline 'A', 'B' or 'C'."""
    stages = {"gray": gray}
    if pipeline == "A":
        gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
        grad = cv2.convertScaleAbs(np.hypot(gx, gy))
    else:
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        grad = cv2.convertScaleAbs(cv2.Sobel(smooth, cv2.CV_64F, 1, 0))
        stages["smooth"] = smooth
    _, binary = cv2.threshold(grad, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    stages.update(gradient=grad, binary=binary)
    return stages, binary, binary

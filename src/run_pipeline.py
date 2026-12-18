"""Single entry point: raw image file -> annotated image + plate box.

Usage: python src/run_pipeline.py IMAGE [--config configs/final.json] [--out out.png]
"""
import argparse
import json
import time
from pathlib import Path

import cv2

import morphology as mo
import standin as team

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/final.json"


def run_array(gray, cfg):
    """Run on a loaded grayscale image; return (box, stages, times in ms)."""
    t0 = time.perf_counter()
    stages, binary, edges = team.binary_stages(gray, cfg["pipeline"])
    t1 = time.perf_counter()
    mask = binary
    if cfg["pipeline"] == "C":
        mask, morph_stages = mo.refine(binary, cfg)
        stages.update(morph_stages)
    t2 = time.perf_counter()
    # Pipelines A and B have no shape filtering: they keep the largest object.
    use_filter = cfg["filter"] and cfg["pipeline"] == "C"
    box = mo.select_plate(mask, edges, {**cfg, "filter": use_filter})
    t3 = time.perf_counter()
    times = {"segmentation": (t1 - t0) * 1e3, "morphology": (t2 - t1) * 1e3,
             "selection": (t3 - t2) * 1e3}
    return box, stages, times


def run_file(path, cfg):
    """Load a raw image, run the pipeline and draw the detected box."""
    gray, _ = team.load_gray(path)
    box, stages, times = run_array(gray, cfg)
    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if box:
        x, y, w, h = box
        cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    return output, box, stages, times


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default="out.png")
    args = parser.parse_args()
    output, box, _, times = run_file(args.image, json.loads(Path(args.config).read_text()))
    cv2.imwrite(args.out, output)
    print("plate found:", box is not None, "| box (x, y, w, h) at width 600:", box)
    print("time per stage (ms):", {k: round(v, 2) for k, v in times.items()})


if __name__ == "__main__":
    main()

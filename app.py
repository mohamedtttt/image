"""Gradio demo: upload a car photo and see every stage. Run: python app/app.py"""
import json
import sys
from pathlib import Path

import cv2
import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_pipeline import run_file  # noqa: E402

CONFIG = json.loads((ROOT / "configs/final.json").read_text())


def demo(path):
    """Return the result, the intermediate stages and a short text summary."""
    if path is None:
        return None, [], "Upload an image first."
    output, box, stages, times = run_file(path, CONFIG)
    gallery = [(img * 255 if img.max() <= 1 else img, name) for name, img in stages.items()]
    text = f"Box (x, y, w, h): {box}\n" if box else "No plate found.\n"
    text += "\n".join(f"{k}: {v:.1f} ms" for k, v in times.items())
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB), gallery, text


gr.Interface(demo, gr.Image(type="filepath", label="Car photo"),
             [gr.Image(label="Result"), gr.Gallery(label="Stages", columns=4),
              gr.Textbox(label="Measurement")],
             title="License plate localisation").launch()

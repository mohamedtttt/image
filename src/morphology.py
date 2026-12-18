"""Binary morphology, labelling and plate selection. Images are uint8 with values 0/1.

Borders follow the OpenCV default: erosion pads with 1, dilation pads with 0.
SciPy and OpenCV are used only in the pipeline ("fast") paths and in tests.
"""
from collections import deque

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_fill_holes

SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
N8 = N4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def structuring_element(shape, width, height):
    """Return an odd-sized 0/1 structuring element."""
    if width % 2 == 0 or height % 2 == 0:
        raise ValueError("Structuring-element sides must be odd.")
    return cv2.getStructuringElement(SHAPES[shape], (width, height))


def _windows(img, se, pad_value):
    """All neighbourhoods of img, restricted to the active pixels of se."""
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), constant_values=pad_value)
    return sliding_window_view(padded, se.shape)[..., se.astype(bool)]


def erode_np(img, se):
    """Pixel stays 1 only if every pixel under the element is 1."""
    return _windows(img, se, 1).min(axis=-1)


def dilate_np(img, se):
    """Pixel becomes 1 if any pixel under the element is 1."""
    return _windows(img, se, 0).max(axis=-1)


def open_np(img, se):
    """Erosion then dilation: removes structures smaller than the element."""
    return dilate_np(erode_np(img, se), se)


def close_np(img, se):
    """Dilation then erosion: bridges gaps smaller than the element."""
    return erode_np(dilate_np(img, se), se)


def fill_holes_np(img):
    """Flood the background from the border (4-neighbours); what is not reached is filled."""
    h, w = img.shape
    outside = np.zeros((h, w), bool)
    queue = deque((r, c) for r in range(h) for c in range(w)
                  if (r in (0, h - 1) or c in (0, w - 1)) and img[r, c] == 0)
    for r, c in queue:
        outside[r, c] = True
    while queue:
        r, c = queue.popleft()
        for dr, dc in N4:
            y, x = r + dr, c + dc
            if 0 <= y < h and 0 <= x < w and not outside[y, x] and img[y, x] == 0:
                outside[y, x] = True
                queue.append((y, x))
    return (~outside).astype(np.uint8)


def components_np(img):
    """8-connected labelling. Returns a list of (x, y, width, height, area)."""
    h, w = img.shape
    seen = np.zeros((h, w), bool)
    objects = []
    for r0, c0 in zip(*np.nonzero(img)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        stack, pixels = [(r0, c0)], []
        while stack:
            r, c = stack.pop()
            pixels.append((r, c))
            for dr, dc in N8:
                y, x = r + dr, c + dc
                if 0 <= y < h and 0 <= x < w and img[y, x] and not seen[y, x]:
                    seen[y, x] = True
                    stack.append((y, x))
        rows, cols = zip(*pixels)
        objects.append((int(min(cols)), int(min(rows)), int(max(cols) - min(cols) + 1),
                        int(max(rows) - min(rows) + 1), len(pixels)))
    return objects


def refine(binary, cfg):
    """Apply closing / hole filling / opening in the configured order (library versions)."""
    out, stages = binary.copy(), {}
    for step in cfg["order"]:
        if step == "fill":
            out = binary_fill_holes(out).astype(np.uint8)
        else:
            shape, width, height = cfg[step]
            op = cv2.MORPH_CLOSE if step == "close" else cv2.MORPH_OPEN
            out = cv2.morphologyEx(out, op, structuring_element(shape, width, height))
        stages[step] = out
    return out, stages


def select_plate(mask, edges, cfg):
    """Keep objects with plate-like area, aspect ratio and fill; return the best box or None.

    Score = extent (area / box area) * edge density * box_area ** size_power.
    """
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_score = None, 0.0
    for x, y, w, h, area in stats[1:]:
        if cfg["filter"]:
            if not cfg["min_area"] <= area / mask.size <= cfg["max_area"]:
                continue
            if not cfg["min_aspect"] <= w / h <= cfg["max_aspect"]:
                continue
            if area / (w * h) < cfg["min_extent"]:
                continue
            score = area / (w * h) * edges[y:y + h, x:x + w].mean()
            score *= (w * h) ** cfg.get("size_power", 0.0)
        else:
            score = float(area)
        if score > best_score:
            best, best_score = (int(x), int(y), int(w), int(h)), float(score)
    return best

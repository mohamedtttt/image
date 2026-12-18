"""Hand-worked example plus NumPy-vs-library equality checks. Run from the repo root."""
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, "src")
import morphology as mo  # noqa: E402

patch = np.array([[0, 0, 0, 0, 0],
                  [0, 1, 1, 1, 0],
                  [0, 1, 0, 1, 0],
                  [0, 1, 1, 1, 0],
                  [0, 0, 0, 0, 0]], np.uint8)
se = mo.structuring_element("rect", 3, 3)
print("erosion\n", mo.erode_np(patch, se))
print("dilation\n", mo.dilate_np(patch, se))
print("hole filling\n", mo.fill_holes_np(patch))
print("components (x, y, w, h, area):", mo.components_np(patch))

rng = np.random.default_rng(42)
for trial in range(30):
    img = (rng.random((40, 55)) < rng.uniform(0.2, 0.8)).astype(np.uint8)
    for shape in ("rect", "ellipse", "cross"):
        k = mo.structuring_element(shape, 7, 5)
        assert np.array_equal(mo.erode_np(img, k), cv2.erode(img, k))
        assert np.array_equal(mo.dilate_np(img, k), cv2.dilate(img, k))
        assert np.array_equal(mo.open_np(img, k), cv2.morphologyEx(img, cv2.MORPH_OPEN, k))
        assert np.array_equal(mo.close_np(img, k), cv2.morphologyEx(img, cv2.MORPH_CLOSE, k))
    assert np.array_equal(mo.fill_holes_np(img), binary_fill_holes(img))
    stats = cv2.connectedComponentsWithStats(img, connectivity=8)[2][1:]
    assert sorted(mo.components_np(img)) == sorted(tuple(map(int, s)) for s in stats)
print("ALL NUMPY CHECKS PASSED (30 random images)")

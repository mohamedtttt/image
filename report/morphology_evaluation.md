# Morphology, Measurement and Evaluation

> Development-set results only (303 images). Segmentation is a temporary stand-in; rerun
> everything after integrating the team's stages. The 130 test images have not been evaluated.

## Method
Binary edge map -> closing 17x3 (rect) -> hole filling -> opening 5x3 (ellipse) ->
8-connected labelling -> filtering by area (0.2-15 % of image), aspect (1.5-7) and extent
(>= 0.45) -> one box with the highest `extent * edge_density * box_area^0.5`.
Closing joins the vertical strokes of the characters; filling completes the plate region;
opening removes thin noise. Binary values are uint8 0/1. Erosion pads with 1 and dilation
with 0 (OpenCV default). Erosion, dilation, opening, closing, hole filling and labelling are
written in NumPy and match OpenCV/SciPy exactly on 30 random images.
The pipeline itself runs the library versions for speed.

## Table 1. Pipelines (dev)
| Pipeline | Mean IoU | Std | IoU >= 0.5 |
|---|---|---|---|
| A (stand-in) | 0.061 | 0.142 | 2.6 % |
| B (stand-in) | 0.018 | 0.063 | 0.3 % |
| C | 0.306 | 0.349 | 36.3 % |

The team's trivial and Otsu baselines still have to be added to this table.

## Table 2. Structuring-element studies (one factor at a time, reference close 17x3, open 5x3)
| Factor | Values: mean IoU |
|---|---|
| Closing width | 9: 0.219, 17: 0.249, 25: 0.256 |
| Closing height | 3: 0.249, 5: 0.250, 7: 0.264 |
| Closing shape | rect: 0.249, ellipse: 0.228 |
| Opening width | 3: 0.234, 5: 0.249, 9: 0.230 |
| Opening shape | rect: 0.249, ellipse: 0.268 |

Combining the best value of every factor did not give the best result, so the final
configuration is the best one actually measured (factors interact).

## Table 3. Ablations
| Question | Mean IoU |
|---|---|
| With / without morphology | 0.249 / 0.018 |
| With / without hole filling | 0.249 / 0.236 |
| Close-open / open-close | 0.236 / 0.028 |
| With / without area-shape filter | 0.249 / 0.127 |

Opening first erases the thin character edges before closing can join them.

## Failure analysis (final Pipeline C, 303 dev images)
| Outcome | Images |
|---|---|
| IoU >= 0.5 | 110 |
| 0 < IoU < 0.5 | 41 |
| Box on the wrong object | 120 |
| No box | 32 |

The commonest failure is a wrong object. Seen in the stage figures: clutter (trees,
windows, parked cars) gives many plate-like blobs; badges and roof lettering beat the
plate in selection; body edges merge with the plate or weak plate edges are lost at
segmentation, leaving no valid candidate.

**Fix tested:** multiply the score by box_area^p so tiny blobs stop winning. Mean IoU rose
from 0.268 (p=0) to 0.306 (p=0.5). **Next fix (not tested):** local contrast enhancement
and adaptive thresholding in segmentation, and a score that counts dark/light transitions
across the box.

## Time
About 10 ms per image on the build machine (morphology 7.5 ms). Re-measure on Colab.

## Limitations
One plate per image is returned, so images with several plates lose IoU.

## Tools
An AI assistant (Claude) helped write the code and this draft.

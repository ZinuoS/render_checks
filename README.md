# render-checks

Two small checks for ink-detection work on the 9 um Herculaneum scans.

1. **`layer_order_check`**: is your render being read in the right depth direction?
2. **`paired_score`**: does map A read the ink better than map B, with a confidence interval?

Status: synthetic tests pass (`python tests/test_synthetic.py`). All three modes of the first tool and the second tool have been run on real, public segments; the numbers are below. The maps behind those numbers are not published here, so `tests/run_real.sh` and `tests/rescore_cluster.sh` are a record of what was run, not something you can rerun as is.

## Why

**Layer order.** Ink models for these scans are trained on surface volumes whose layers are stacked in one fixed order along the mesh normal. A renderer that orients normals differently, for example always outward from the scroll axis, writes the same layers in the opposite order for some meshes. The reader then sees a reversed stack. Its map still looks like a map, and it scores far below the correct reading, though not at chance.

**Paired scoring.** A placement or shift test tells you whether one map carries ink signal. It does not tell you whether one map carries more than another: two maps can each be highly significant while the difference between them is noise. `paired_score` resamples tiles, with the same draw for both maps, and reports an interval on the AUC difference.

## Results on real data

Two public segments. PHerc. 0343P `20250511003658`, scored against the camera-truth benchmark (`DomRusso2/ir-truth-9um`: an infrared photograph registered to the 8.64 um render). PHerc. 0009B `20250919125754`, scored against the organisers' ink labels (ink at label >= 224, background <= 32 within 2 mm of the label box, restricted to the footprint of the organisers' 2.4 um prediction map). Every interval below is a tile bootstrap within that one segment, 1 mm tiles unless stated.

**The layer-order check catches a reversed stack.** One mesh, rendered by the organisers and by our pipeline with the normal flipped, read with `reader-v3`:

| render | forward AUC | reverse AUC | verdict |
|---|---|---|---|
| organisers' surface volume | 0.774 | 0.572 | forward carries the ink |
| our render, normal flipped | 0.566 | 0.784 | REVERSE carries the ink |

Reading the flipped render forward costs 0.22 AUC (paired difference -0.218, 95 % interval [-0.315, -0.125]) and nothing in the map shows it.

**The volume check needs no ink model.** Our renderer applied to the same mesh at both normal signs, compared layer by layer with the organisers' surface volume:

| our render | mean layer correlation, same order | flipped order | verdict |
|---|---|---|---|
| normal +1 | 0.951 | 0.076 | same order |
| normal -1 | 0.076 | 0.951 | REVERSED |

**The mesh check** reports which side the mesh normal points to. villa's tifxyz normal is dP/drow x dP/dcol. On this one segment the organisers' layer order follows that normal; we have not checked another, so the tool labels its advice as unverified and points to the volume check.

**A per-map test can pass while the comparison does not.** Snapping the mesh to the sheet centre, camera truth:

| map | AUC | z, this tool's shift null | z, the benchmark's placement test |
|---|---|---|---|
| snapped | 0.809 | 4.2 | 5.06 |
| unsnapped | 0.784 | 4.0 | 4.49 |
| paired difference, 95 % | +0.025 [-0.018, +0.075] | | |

Each map carries ink signal by either null. The gain between them is not shown. We had read the two z scores as evidence of a gain; that was our misreading, not a fault of the benchmark's test.

**Worked example: Argus V3 against `reader-v3`.** The rule was fixed in a dated file before the Argus weights were downloaded (private notebook; available on request). What "held out" means here: neither model's published label list includes 0009B `20250919125754`, but both lists include 14 other segments of the same scroll, among them the two with adjacent timestamps, and we have not checked spatial overlap. The camera-truth segment is in both training sets.

| comparison | A | B | A - B, 97.5 % interval |
|---|---|---|---|
| Argus V3 vs reader-v3, 0009B labels (segment held out, scroll in training) | 0.936 | 0.929 | +0.007 [+0.002, +0.012] |
| Argus V3 vs reader-v3, camera truth (in training for both) | 0.888 | 0.774 | +0.114 [+0.067, +0.166] |
| Argus V3 mean of windows at -2, 0, +2 vs Argus V3 window 0, 0009B | 0.936 | 0.936 | +0.000 [-0.002, +0.003] |
| the same, camera truth | 0.896 | 0.888 | +0.008 [-0.002, +0.021] |

The 97.5 % level (two-sided, alpha 0.025) is used in this table because two comparisons were tested on each benchmark. On the 0009B segment Argus V3 scores higher by 0.007, and the interval stays above zero at 2 mm and 5 mm tiles ([+0.002, +0.013] and [+0.003, +0.012]). That is one segment, with labels drawn on CT, on a scroll both models trained on. The Argus V3 card reports about one AUC point from averaging the three windows; on these two segments we did not see it. The card does not say which segments or settings its figure is for, and we tested only these two. Reverse-order AUC is 0.53 to 0.57 for both models. All single-window maps are 8-bit, so their AUCs are exact.

Tile size matters for weaker results. A centring procedure gave +0.069 on camera truth with a 97.5 % interval of [+0.004, +0.140] at 1 mm tiles and [-0.009, +0.149] at 2 mm, and -0.061 [-0.085, -0.041] on the 0009B labels.

## Install

    git clone https://github.com/ZinuoS/render-checks && cd render-checks
    pip install .            # or: pip install numpy tifffile opencv-python-headless zarr
    pip install scipy && python tests/test_synthetic.py   # optional self-test, no scroll data needed

After `pip install .` the tools are also on the path as `layer-order-check` and `paired-score`.

## Use

    # 1a. mesh: which side does the mesh normal point to? (axis = umbilicus x y at the segment's height, in volume voxels)
    python -m render_checks.layer_order_check mesh SEGMENT_DIR --axis 2463 2253

    # 1b. volume: your render against a reference render of the same mesh window
    python -m render_checks.layer_order_check volume mine.zarr reference.zarr

    # 1c. maps: forward and reverse ink maps against a truth mask
    python -m render_checks.layer_order_check maps --forward fwd.tif --reverse rev.tif \
        --ink truth_ink.png --noink truth_noink.png --valid valid.png --px-um 8.64

    # 2. paired score, binary truth masks
    python -m render_checks.paired_score --a mapA.tif --b mapB.tif \
        --ink truth_ink.png --noink truth_noink.png --valid valid.png --px-um 8.64 --json out.json

    # 2. paired score, label image (ink >= 224, background <= 32)
    python -m render_checks.paired_score --a mapA.tif --b mapB.tif --labels labels.tif --px-um 9.6 --fit resize

Example output of the last form:

    446 tiles of 1 mm, 611116 ink px, 3690702 no-ink px
    A: AUC 0.9357  95% [0.9180, 0.9514]
    B: AUC 0.9286  95% [0.9091, 0.9459]
    A - B: +0.0071  95% [+0.0030, +0.0116]  97.5% [+0.0024, +0.0122]  -> A better (at 95 %)

## Inputs and conventions

- **Maps and masks**: 2-D TIFF, PNG or `.npy`. `--px-um` is required; it sets the tile and box sizes. A map whose size differs from the truth is an error unless you pass `--fit pad` or `--fit resize`. Resizing smooths a map, so do not compare a resized map with a native one.
- **Volumes**: `(layers, H, W)` as OME-Zarr or plain zarr, a TIFF stack, or `.npy`. A folder of per-layer TIFFs is not read; stack it first. If the two volumes have different layer counts, the central layers of the deeper one are used.
- **Forward and reverse maps**: run your ink model once on the stack as rendered and once with the layer order reversed (villa's `infer` has `--direction forward|reverse`).
- **Offsets** in the volume check: offset k means layer i of yours matches layer i + k of the reference (of the flipped reference, in the flipped case).
- **Verdicts** use the 95 % interval. The 97.5 % interval is printed for when you make two comparisons.

## What the output means

- `mesh` prints which side the villa-convention normal points to and what that implies for a renderer that follows it and for one that flips normals outward. It refuses when the radial component is weak or changes sign across the mesh.
- `volume` prints the mean layer-to-layer correlation in the same order and in the flipped order, the best constant offset in each, and "unclear" if neither order correlates above 0.3.
- `maps` prints the two AUCs and their difference with a 95 % interval.
- `paired_score` prints the tile count, each map's exact rank AUC with a 95 % interval, and the difference with 95 % and 97.5 % intervals. With `--nshift` it also prints a per-map z and p against random circular shifts of the truth; that is a quick stand-in for a benchmark's own placement test, and is unstable below about 200 shifts.

## Limits

- An interval here describes one segment. It says nothing about other segments or scrolls.
- The bootstrap treats tiles as independent. Ink maps are spatially correlated, so at any tile count the interval is somewhat too narrow, and badly so when tiles are close to the correlation length of the map. Rerun with `--tile-mm 2` and `5`, and do not lean on an interval that only just clears zero. Below 20 tiles the tool warns; with one tile it refuses.
- The mesh check needs the scroll axis near the segment, rests on a rule verified on one segment, and says nothing about which face of the sheet carries ink.
- An AUC against labels drawn on CT renders is weaker evidence than an AUC against a photograph.

## Write-up

`docs/note.pdf`: a four-page note with the method, the results above and what did not help `reader-v3` at 8.64 um.

## Licence

MIT.

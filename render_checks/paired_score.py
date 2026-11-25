"""Paired scoring of ink maps against a truth mask.

Answers "does map A read the ink better than map B?" with a paired tile-bootstrap
interval on the AUC difference. A per-map significance test (random placement,
shift null) says whether each map carries ink signal; it does not say whether one
map carries more than the other. This script reports both, side by side.

Truth is given either as binary ink / no-ink masks (for example the camera-truth
benchmark DomRusso2/ir-truth-9um) or as a label image with two thresholds.

Examples
--------
  # camera truth, two maps
  python -m render_checks.paired_score --a snapped.tif --b unsnapped.tif \
      --ink truth_ink.png --noink truth_noink.png --valid valid.png --px-um 8.64

  # label image (ink >= 224, background <= 32), one map
  python -m render_checks.paired_score --a map.tif --labels labels.tif --px-um 9.6
"""
import argparse
import json
import sys
import warnings

import numpy as np

NBINS = 4096


def load(path):
    """Read a 2-D image (tif, png, jpg, npy) as float32. A trailing colour axis gives its first channel;
    a (planes, H, W) stack gives its first plane, with a warning."""
    p = str(path)
    if p.endswith(".npy"):
        a = np.load(p)
    elif p.lower().endswith((".tif", ".tiff")):
        import tifffile
        a = tifffile.imread(p)
    else:
        import cv2
        a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FileNotFoundError(p)
    if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 4:
        a = a[..., 0]
    elif a.ndim == 3:
        if a.shape[0] > 1:
            warnings.warn(f"{p}: stack of {a.shape[0]} planes, using the first")
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{p}: expected a 2-D image, got shape {a.shape}")
    return np.asarray(a, dtype=np.float32)


def binary(path):
    """A binary mask from an image of any range: true where the value exceeds half the maximum."""
    a = load(path)
    return a > (a.max() / 2.0) if a.max() > 0 else np.zeros(a.shape, bool)


def fit(a, shape, mode=None):
    """Bring a map onto the truth canvas. A size mismatch is an error unless a mode is given:
    pad = top-left aligned crop or zero pad; resize = area resize (this smooths the map, so do
    not compare a resized map with a native one)."""
    if a.shape == tuple(shape):
        return a
    if mode is None:
        raise ValueError(f"map shape {a.shape} differs from the truth canvas {tuple(shape)}; pass --fit pad or --fit resize")
    if mode == "resize":
        import cv2
        return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    out = np.zeros(shape, np.float32)
    h, w = min(a.shape[0], shape[0]), min(a.shape[1], shape[1])
    out[:h, :w] = a[:h, :w]
    return out


def auc_from_hist(h):
    """AUC from a (bins, 2) histogram; column 0 = no-ink counts, column 1 = ink counts. Ties count 0.5."""
    n0, n1 = h[:, 0], h[:, 1]
    below = np.cumsum(n0) - n0
    den = n1.sum() * n0.sum()
    return float((n1 * (below + 0.5 * n0)).sum() / den) if den > 0 else float("nan")


def auc_exact(x, y):
    """Exact rank AUC (Mann-Whitney, ties 0.5) of values x for boolean labels y."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]          # average rank, 1-based
    n1 = int(y.sum()); n0 = y.size - n1
    return float((rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)) if n1 and n0 else float("nan")


def quantise(a, use):
    """Rank-preserving bins. If the map has at most NBINS distinct values in the scored area (for example
    an 8-bit map) each value gets its own bin and histogram AUCs are exact. Otherwise bins have equal
    mass, so the binning error is the same small amount whatever the shape of the map's distribution."""
    v = a[use]
    u = np.unique(v)
    edges = u[1:] if u.size <= NBINS else np.unique(np.quantile(v, np.linspace(0, 1, NBINS + 1)[1:-1]))
    return np.searchsorted(edges, a, side="right").astype(np.int32), int(edges.size + 1)


def tile_ids(shape, tile_px):
    yy = (np.arange(shape[0], dtype=np.int32) // tile_px)[:, None]
    xx = (np.arange(shape[1], dtype=np.int32) // tile_px)[None, :]
    return yy * (shape[1] // tile_px + 1) + xx


def tile_hist(q, nb, ink, use, tid_compact, ntile):
    """Per-tile histograms, shape (ntile, nb, 2)."""
    flat = (tid_compact[use].astype(np.int64) * nb + q[use]) * 2 + ink[use].astype(np.int64)
    return np.bincount(flat, minlength=ntile * nb * 2).reshape(ntile, nb, 2).astype(np.float64)


def score(maps, ink, noink, valid=None, px_um=8.64, tile_mm=1.0, nboot=2000, nshift=200, seed=0):
    """Score one or two maps. maps: dict name -> 2-D array on the truth canvas. Returns a dict.

    Point estimates are exact rank AUCs. Intervals resample tiles with replacement, the same draw
    for every map. They describe this one segment; tiles are treated as independent, which spatially
    correlated maps violate, so check that a conclusion survives a larger --tile-mm."""
    if nboot < 1 or tile_mm <= 0:
        raise ValueError("nboot must be at least 1 and tile_mm positive")
    names = list(maps)
    for n in names:
        if maps[n].shape != ink.shape:
            raise ValueError(f"map {n} has shape {maps[n].shape}, truth has {ink.shape}")
    if noink.shape != ink.shape or (valid is not None and valid.shape != ink.shape):
        raise ValueError("ink, no-ink and valid masks must have the same shape")
    rng = np.random.default_rng(seed)
    cover = np.ones(ink.shape, bool) if valid is None else valid.copy()
    for n in names:
        cover &= np.isfinite(maps[n])                         # NaN or inf pixels are never scored
    use = (ink | noink) & cover
    if ink[use].sum() == 0 or (~ink[use]).sum() == 0:
        raise ValueError("truth has no ink or no background inside the scored area")
    tile_px = max(1, int(round(tile_mm * 1000.0 / px_um)))
    tid = tile_ids(ink.shape, tile_px)
    uniq, inv = np.unique(tid[use], return_inverse=True)
    ntile = len(uniq)
    if ntile < 2:
        raise ValueError(f"only {ntile} tile holds scored pixels; use a smaller --tile-mm")
    if ntile < 20:
        warnings.warn(f"only {ntile} tiles: the bootstrap interval is unreliable")
    tidc = np.zeros(ink.shape, np.int32)
    tidc[use] = inv
    Q, NB, H = {}, {}, {}
    for n in names:
        Q[n], NB[n] = quantise(np.where(cover, maps[n], 0), use)
        H[n] = tile_hist(Q[n], NB[n], ink, use, tidc, ntile)
    res = {"n_ink": int(ink[use].sum()), "n_noink": int((~ink[use]).sum()), "n_tiles": int(ntile),
           "tile_px": tile_px, "tile_mm": tile_mm, "nboot": nboot, "maps": {}}
    for n in names:
        res["maps"][n] = {"auc": auc_exact(maps[n][use], ink[use]), "auc_binned": auc_from_hist(H[n].sum(0)),
                          "bins": NB[n]}

    draws = np.empty((nboot, len(names)))
    for i in range(nboot):
        w = np.bincount(rng.integers(0, ntile, ntile), minlength=ntile).astype(np.float64)
        for j, n in enumerate(names):
            draws[i, j] = auc_from_hist(np.tensordot(w, H[n], 1))
    res["nboot_dropped"] = int(np.isnan(draws).any(1).sum())   # draws with no ink or no background
    for j, n in enumerate(names):
        res["maps"][n]["ci95"] = [float(np.nanquantile(draws[:, j], 0.025)), float(np.nanquantile(draws[:, j], 0.975))]

    # shift null: move the truth by a random circular shift and rescore where it lands on scorable map
    if nshift > 0:
        null = np.full((nshift, len(names)), np.nan)
        Hh, Ww = ink.shape
        n_ink = ink[use].sum()
        for i in range(nshift):
            dy, dx = int(rng.integers(Hh // 8, Hh - Hh // 8)), int(rng.integers(Ww // 8, Ww - Ww // 8))
            ink_s = np.roll(ink, (dy, dx), (0, 1))
            use_s = np.roll(use, (dy, dx), (0, 1)) & cover
            if ink_s[use_s].sum() < 0.5 * n_ink:              # too much of the truth fell off the rendered area
                continue
            for j, n in enumerate(names):
                flat = Q[n][use_s].astype(np.int64) * 2 + ink_s[use_s]
                null[i, j] = auc_from_hist(np.bincount(flat, minlength=NB[n] * 2).reshape(NB[n], 2).astype(np.float64))
        kept = int(np.isfinite(null[:, 0]).sum())
        res["nshift_kept"] = kept
        for j, n in enumerate(names):
            a = res["maps"][n]["auc"]
            if kept < 20:
                continue
            m, s = float(np.nanmean(null[:, j])), float(np.nanstd(null[:, j]))
            res["maps"][n].update(null_mean=m, null_sd=s, z=(a - m) / s if s > 0 else float("nan"),
                                  p_shift=float(((null[:, j] >= a).sum() + 1) / (kept + 1)))

    if len(names) == 2:
        a, b = names
        d = draws[:, 0] - draws[:, 1]
        delta = res["maps"][a]["auc"] - res["maps"][b]["auc"]
        ci95 = [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))]
        ci975 = [float(np.nanquantile(d, 0.0125)), float(np.nanquantile(d, 0.9875))]
        verdict = (f"{a} better" if ci95[0] > 0 else f"{b} better" if ci95[1] < 0 else "no difference shown")
        res["paired"] = {"a": a, "b": b, "delta": float(delta), "ci95": ci95, "ci975": ci975, "verdict_95": verdict}
    return res


def truth_from_args(args):
    if args.labels:
        L = load(args.labels)
        ink, noink = L >= args.ink_min, L <= args.bg_max
        if not ink.any():
            raise ValueError(f"no label pixel is >= {args.ink_min}")
        if args.box_mm is not None and args.box_mm >= 0:      # keep background near the labelled ink only
            ys, xs = np.nonzero(ink)
            m = int(round(args.box_mm * 1000.0 / args.px_um))
            box = np.zeros(L.shape, bool)
            box[max(0, ys.min() - m):ys.max() + m + 1, max(0, xs.min() - m):xs.max() + m + 1] = True
            noink &= box
    else:
        ink, noink = binary(args.ink), binary(args.noink)
    valid = binary(args.valid) if args.valid else None
    if args.mask:
        mk = fit(load(args.mask), ink.shape, args.fit) > 0
        valid = mk if valid is None else (valid & mk)
    return ink, noink, valid


def add_truth_args(ap):
    ap.add_argument("--ink", help="binary ink mask (png/tif), bright = ink")
    ap.add_argument("--noink", help="binary no-ink mask, bright = certainly no ink")
    ap.add_argument("--valid", help="optional binary mask of the area that may be scored")
    ap.add_argument("--labels", help="label image, used instead of --ink/--noink")
    ap.add_argument("--ink-min", type=float, default=224, help="label >= this is ink (default 224)")
    ap.add_argument("--bg-max", type=float, default=32, help="label <= this is background (default 32)")
    ap.add_argument("--box-mm", type=float, default=2.0,
                    help="with --labels: keep background within this margin of the ink bounding box (negative: no box)")
    ap.add_argument("--mask", help="optional coverage image (non-zero = rendered); the scored area is restricted to it")
    ap.add_argument("--px-um", type=float, required=True, help="pixel size of the truth canvas in micrometres (sets the tile and box sizes)")
    ap.add_argument("--fit", choices=("pad", "resize"), default=None,
                    help="how to bring a map of another size onto the truth canvas (default: a size mismatch is an error)")
    ap.add_argument("--tile-mm", type=float, default=1.0, help="bootstrap tile size; rerun at 2 and 5 to check a conclusion")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)


def write_json(res, path):
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="map A")
    ap.add_argument("--b", help="map B (omit to score A alone)")
    add_truth_args(ap)
    ap.add_argument("--nshift", type=int, default=200, help="random shifts for the per-map null (0 to skip)")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)
    if not args.labels and not (args.ink and args.noink):
        ap.error("give --ink and --noink, or --labels")
    ink, noink, valid = truth_from_args(args)
    maps = {"A": fit(load(args.a), ink.shape, args.fit)}
    if args.b:
        maps["B"] = fit(load(args.b), ink.shape, args.fit)
    res = score(maps, ink, noink, valid, args.px_um, args.tile_mm, args.nboot, args.nshift, args.seed)
    res["inputs"] = {"a": args.a, "b": args.b}
    print(f"{res['n_tiles']} tiles of {args.tile_mm:g} mm, {res['n_ink']} ink px, {res['n_noink']} no-ink px")
    for n, r in res["maps"].items():
        z = f"  shift null {r['null_mean']:.3f}, z {r['z']:.2f}, p {r['p_shift']:.4f}" if "z" in r else ""
        print(f"{n}: AUC {r['auc']:.4f}  95% [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]{z}")
    if "paired" in res:
        p = res["paired"]
        print(f"A - B: {p['delta']:+.4f}  95% [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]  "
              f"97.5% [{p['ci975'][0]:+.4f}, {p['ci975'][1]:+.4f}]  -> {p['verdict_95']} (at 95 %)")
    if args.json:
        write_json(res, args.json)
    return res


def cli():
    main()


if __name__ == "__main__":
    main()

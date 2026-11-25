"""Is this render being read in the right depth direction?

Ink models for the 9 um scans are trained on surface volumes whose layers are
stacked in one fixed order along the mesh normal. A renderer that orients the
normal differently (for example "always outward from the scroll axis") writes
the same layers in the opposite order for some meshes. The reader then sees a
reversed stack: its map looks plausible and scores far below the correct reading.
Nothing in the map itself shows the error.

Three checks, cheapest first:

  mesh    tifxyz mesh + scroll axis -> does the mesh normal point outward or inward?
  volume  your render vs a reference render of the same mesh -> same order or flipped?
  maps    forward and reverse ink maps vs a truth mask -> which direction carries the ink?

Examples
--------
  python -m render_checks.layer_order_check mesh SEGMENT_DIR --axis 4010 3980
  python -m render_checks.layer_order_check volume mine.zarr reference.zarr
  python -m render_checks.layer_order_check maps --forward fwd.tif --reverse rev.tif \
      --ink truth_ink.png --noink truth_noink.png --valid valid.png --px-um 8.64
"""
import argparse
import json
import os

import numpy as np


# ----------------------------------------------------------------------------- mesh
def read_tifxyz(d):
    import tifffile
    X, Y, Z = (tifffile.imread(os.path.join(d, f"{k}.tif")).astype(np.float64) for k in "xyz")
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z) & (X > 0) & (Y > 0) & (Z > 0)
    return X, Y, Z, ok


def grid_normals(X, Y, Z, ok):
    """Unit normal n = dP/dcol x dP/drow by central differences on the stored grid."""
    P = np.stack([X, Y, Z], -1)
    du = np.zeros_like(P); dv = np.zeros_like(P)
    du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dv[1:-1, :] = P[2:, :] - P[:-2, :]
    n = np.cross(du, dv)
    nrm = np.linalg.norm(n, axis=-1)
    good = ok.copy()
    good[:, 1:-1] &= ok[:, 2:] & ok[:, :-2]
    good[1:-1, :] &= ok[2:, :] & ok[:-2, :]
    good[0, :] = good[-1, :] = False; good[:, 0] = good[:, -1] = False
    good &= nrm > 0
    n[good] /= nrm[good][:, None]
    return n, good


def check_mesh(d, axis_xy, win=64, min_abs=0.3):
    X, Y, Z, ok = read_tifxyz(d)
    n, good = grid_normals(X, Y, Z, ok)
    H, W = X.shape
    vals = []
    for fr in (0.25, 0.5, 0.75):
        for fc in (0.25, 0.5, 0.75):
            r0, c0 = int(H * fr) - win // 2, int(W * fc) - win // 2
            sl = (slice(max(r0, 0), r0 + win), slice(max(c0, 0), c0 + win))
            g = good[sl]
            if g.sum() < 50:
                continue
            rx, ry = X[sl][g] - axis_xy[0], Y[sl][g] - axis_xy[1]
            rr = np.hypot(rx, ry)
            vals.append(float(np.median((n[sl][g][:, 0] * rx + n[sl][g][:, 1] * ry) / np.maximum(rr, 1e-9))))
    med = float(np.median(vals)) if vals else 0.0
    consistent = bool(vals) and abs(med) >= min_abs and all(v * med > 0 for v in vals)
    flip = {"outward": "inward", "inward": "outward"}
    grid = ("outward" if med > 0 else "inward") if consistent else "unclear"
    return {"grid_shape": [int(H), int(W)], "radial_medians": [round(v, 3) for v in vals], "radial_median": med,
            "consistent": consistent, "grid_normal_points": grid,
            "villa_normal_points": flip.get(grid, "unclear")}


def explain_mesh(res):
    """villa's tifxyz normal is dP/drow x dP/dcol, the negative of the grid cross product used here, by
    construction. On the one segment where we compared against an organiser surface volume
    (PHerc0343P 20250511003658) the organisers' layer order follows the villa normal."""
    if not res["consistent"]:
        return ("UNCLEAR: the radial component of the normal is weak or changes sign across the mesh "
                f"(window medians {res['radial_medians']}). Check the axis, or use the `volume` or `maps` check.")
    lib = res["villa_normal_points"]
    lines = [f"villa-convention normal (dP/drow x dP/dcol) points {lib} from the axis "
             f"(median radial component {-res['radial_median']:+.2f}).",
             "UNVERIFIED RULE, checked on one segment only: the reference layer order follows the villa normal. If so:",
             "  renderer stacking along the villa normal: read forward."]
    if lib == "outward":
        lines.append("  renderer that flips normals to point outward: no flip happens for this mesh, read forward.")
    else:
        lines.append("  renderer that flips normals to point outward: your stack is reversed for this mesh, read it in reverse.")
    lines.append("Confirm with the `volume` check against a reference render of the same mesh.")
    res["advice"] = lines[1:]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- volume
def open_volume(p):
    """A (layers, H, W) array from a zarr (array or group with '0'), a tif stack or a npy file."""
    if p.endswith(".npy"):
        return np.load(p, mmap_mode="r")
    if p.lower().endswith((".tif", ".tiff")):
        import tifffile
        return tifffile.imread(p)
    import zarr
    g = zarr.open(p, mode="r")
    return g["0"] if hasattr(g, "keys") and "0" in g else g


def check_volume(pa, pb, crop=1024, step=4, min_corr=0.3):
    """Layer-by-layer correlation of two renders of the same mesh window, in the same and in the flipped order.
    If the layer counts differ, the central layers of the deeper stack are used. A reported offset k means
    layer i of `mine` matches layer i + k of the reference (of the flipped reference, in the flipped case)."""
    A, B = open_volume(pa), open_volume(pb)
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError(f"expected (layers, H, W) volumes, got shapes {A.shape} and {B.shape}")
    L = min(A.shape[0], B.shape[0])
    a0, b0 = (A.shape[0] - L) // 2, (B.shape[0] - L) // 2
    H, W = min(A.shape[1], B.shape[1]), min(A.shape[2], B.shape[2])
    h, w = min(crop, H), min(crop, W)
    y0, x0 = (H - h) // 2, (W - w) // 2
    step = max(1, min(step, h // 64, w // 64))
    a = np.asarray(A[a0:a0 + L, y0:y0 + h:step, x0:x0 + w:step], dtype=np.float32).reshape(L, -1)
    b = np.asarray(B[b0:b0 + L, y0:y0 + h:step, x0:x0 + w:step], dtype=np.float32).reshape(L, -1)
    keep = (a.max(0) > 0) & (b.max(0) > 0)
    if keep.sum() < 500:
        raise ValueError(f"only {int(keep.sum())} sampled pixels are non-empty in both renders' central crop; "
                         "check that they cover the same mesh window, or raise --crop")
    a, b = a[:, keep], b[:, keep]
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-9)
    C = a @ b.T / a.shape[1]                       # C[i, j] = corr(layer i of A, layer j of B)
    same = float(np.mean(np.diag(C)))
    flip = float(np.mean(np.diag(C[:, ::-1])))

    def best(Cm):                                  # best constant layer offset, keeping at least half the layers
        return max((float(np.mean(np.diag(Cm, k))), k) for k in range(-(L // 2), L // 2 + 1))
    bs, bf = best(C), best(C[:, ::-1])
    if max(bs[0], bf[0]) < min_corr:
        verdict = "unclear: the renders do not correlate in either order (different window, depth range or mesh?)"
    else:
        verdict = "same order" if bs[0] > bf[0] + 0.05 else "REVERSED" if bf[0] > bs[0] + 0.05 else "unclear"
    return {"layers": int(L), "layers_mine": int(A.shape[0]), "layers_reference": int(B.shape[0]), "pixels": int(keep.sum()),
            "corr_same": same, "corr_flipped": flip,
            "best_same": {"corr": bs[0], "layer_offset": int(bs[1])},
            "best_flipped": {"corr": bf[0], "layer_offset": int(bf[1])}, "verdict": verdict}


# ----------------------------------------------------------------------------- maps
def check_maps(forward, reverse, ink, noink, valid, px_um, **kw):
    from .paired_score import score
    res = score({"forward": forward, "reverse": reverse}, ink, noink, valid, px_um, **kw)
    p = res["paired"]
    if p["ci95"][0] > 0:
        res["verdict"] = "forward carries the ink"
    elif p["ci95"][1] < 0:
        res["verdict"] = "REVERSE carries the ink: this render is stacked against the reader's order"
    else:
        res["verdict"] = "unclear: neither direction is better at 95 %"
    return res


# ----------------------------------------------------------------------------- cli
def main(argv=None):
    from .paired_score import add_truth_args, truth_from_args, load, fit, write_json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mesh", help="tifxyz mesh + scroll axis")
    m.add_argument("segment", help="directory with x.tif, y.tif, z.tif")
    m.add_argument("--axis", nargs=2, type=float, required=True, metavar=("X", "Y"),
                   help="scroll axis (umbilicus) position in volume x, y at the segment's height")
    v = sub.add_parser("volume", help="your render vs a reference render of the same mesh")
    v.add_argument("mine"); v.add_argument("reference")
    v.add_argument("--crop", type=int, default=1024)
    k = sub.add_parser("maps", help="forward and reverse ink maps vs truth")
    k.add_argument("--forward", required=True); k.add_argument("--reverse", required=True)
    add_truth_args(k)
    for s in (m, v, k):
        s.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)
    if args.cmd == "mesh":
        res = check_mesh(args.segment, args.axis); print(explain_mesh(res))
    elif args.cmd == "volume":
        res = check_volume(args.mine, args.reference, args.crop)
        print(f"layer correlation, same order {res['corr_same']:.3f}, flipped {res['corr_flipped']:.3f} "
              f"(best same {res['best_same']['corr']:.3f} at offset {res['best_same']['layer_offset']:+d}, "
              f"best flipped {res['best_flipped']['corr']:.3f} at offset {res['best_flipped']['layer_offset']:+d})\n-> {res['verdict']}")
    else:
        if not args.labels and not (args.ink and args.noink):
            ap.error("give --ink and --noink, or --labels")
        ink, noink, valid = truth_from_args(args)
        res = check_maps(fit(load(args.forward), ink.shape, args.fit), fit(load(args.reverse), ink.shape, args.fit),
                         ink, noink, valid, args.px_um, tile_mm=args.tile_mm, nboot=args.nboot, nshift=0, seed=args.seed)
        r = res["maps"]; p = res["paired"]
        print(f"forward AUC {r['forward']['auc']:.4f}, reverse AUC {r['reverse']['auc']:.4f}, "
              f"difference {p['delta']:+.4f} 95% [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] ({res['n_tiles']} tiles)\n-> {res['verdict']}")
    if args.json:
        write_json(res, args.json)
    return res


def cli():
    main()


if __name__ == "__main__":
    main()

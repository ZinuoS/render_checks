"""Synthetic tests: no scroll data needed. Run: python tests/test_synthetic.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from render_checks.paired_score import score
from render_checks.layer_order_check import check_mesh, check_volume, check_maps, explain_mesh

rng = np.random.default_rng(1)


def truth(shape=(600, 800)):
    ink = np.zeros(shape, bool)
    for _ in range(60):  # short strokes
        y, x = rng.integers(40, shape[0] - 40), rng.integers(40, shape[1] - 60)
        ink[y:y + 4, x:x + rng.integers(15, 50)] = True
    return ink, ~ink


def test_paired_detects_real_gain_and_ignores_none():
    ink, noink = truth()
    noise = lambda: rng.normal(0, 1, ink.shape).astype(np.float32)
    weak, strong = 0.6 * ink + noise(), 1.2 * ink + noise()
    r = score({"A": strong, "B": weak}, ink, noink, px_um=20, nboot=400, nshift=40)
    assert r["paired"]["ci95"][0] > 0, r["paired"]
    assert r["maps"]["A"]["z"] > 3 and r["maps"]["B"]["z"] > 3
    # two maps of equal strength with independent noise: both significant alone, no difference between them
    r = score({"A": 0.6 * ink + noise(), "B": weak}, ink, noink, px_um=20, nboot=400, nshift=40)
    assert r["paired"]["ci95"][0] < 0 < r["paired"]["ci95"][1], r["paired"]
    assert r["maps"]["A"]["z"] > 3 and r["maps"]["B"]["z"] > 3
    print("paired_score ok:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["paired"].items() if k != "verdict_95"})


def test_scoring_is_rank_based_and_refuses_bad_input():
    from render_checks.paired_score import fit
    ink, noink = truth()
    x = (0.8 * ink + rng.normal(0, 1, ink.shape)).astype(np.float32)
    base = score({"A": x}, ink, noink, px_um=20, nboot=200, nshift=0)["maps"]["A"]
    for f in (lambda v: 1 / (1 + np.exp(-(6 * v - 9))), lambda v: np.exp(3 * v), lambda v: np.round(v * 20)):
        r = score({"A": f(x.astype(np.float64)).astype(np.float32)}, ink, noink, px_um=20, nboot=200, nshift=0)["maps"]["A"]
        if f(np.array([0.11])) != f(np.array([0.12])):          # strictly monotone: the exact AUC must not move
            assert abs(r["auc"] - base["auc"]) < 1e-6, (r["auc"], base["auc"])  # float32 saturation makes a few ties
        assert abs(r["auc_binned"] - r["auc"]) < 2e-3, r      # and the binned AUC used by the bootstrap tracks it
        assert base["ci95"][0] - 0.01 < r["ci95"][0] < r["ci95"][1] < base["ci95"][1] + 0.01
    y = x.copy(); y[::7, ::5] = np.nan                         # NaN pixels are dropped, not fatal
    assert np.isfinite(score({"A": y}, ink, noink, px_um=20, nboot=50, nshift=0)["maps"]["A"]["auc"])
    for bad in (lambda: score({"A": x}, ink, noink, px_um=20, tile_mm=1000, nboot=50, nshift=0),   # one tile
                lambda: fit(x[:100, :100], ink.shape),                                             # silent padding
                lambda: score({"A": x}, ink, noink, px_um=20, nboot=0)):
        try:
            bad(); raise AssertionError("should have refused")
        except ValueError:
            pass
    print("rank-based scoring ok")


def test_maps_direction():
    ink, noink = truth()
    fwd = 1.0 * ink + rng.normal(0, 1, ink.shape)
    rev = 0.1 * ink + rng.normal(0, 1, ink.shape)
    assert check_maps(fwd, rev, ink, noink, None, 20, nboot=300, nshift=0)["verdict"].startswith("forward")
    assert check_maps(rev, fwd, ink, noink, None, 20, nboot=300, nshift=0)["verdict"].startswith("REVERSE")
    print("maps check ok")


def test_volume_order():
    L, H, W = 31, 256, 256
    base = rng.normal(0, 1, (L, H, W)).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    ref = gaussian_filter(base, (2, 3, 3)) * 50 + 120
    with tempfile.TemporaryDirectory() as d:
        np.save(f"{d}/ref.npy", ref)
        np.save(f"{d}/same.npy", ref + rng.normal(0, 2, ref.shape))
        np.save(f"{d}/flip.npy", ref[::-1] + rng.normal(0, 2, ref.shape))
        assert check_volume(f"{d}/same.npy", f"{d}/ref.npy", step=1)["verdict"] == "same order"
        assert check_volume(f"{d}/flip.npy", f"{d}/ref.npy", step=1)["verdict"] == "REVERSED"
        big = gaussian_filter(rng.normal(0, 1, (65, H, W)).astype(np.float32), (2, 3, 3)) * 50 + 120
        np.save(f"{d}/big.npy", big); np.save(f"{d}/cut.npy", big[17:48]); np.save(f"{d}/cutflip.npy", big[17:48][::-1])
        assert check_volume(f"{d}/cut.npy", f"{d}/big.npy", step=1)["verdict"] == "same order"      # 31 of 65 layers
        assert check_volume(f"{d}/cutflip.npy", f"{d}/big.npy", step=1)["verdict"] == "REVERSED"
        np.save(f"{d}/other.npy", gaussian_filter(rng.normal(0, 1, (L, H, W)).astype(np.float32), (2, 3, 3)) * 50 + 120)
        assert check_volume(f"{d}/other.npy", f"{d}/ref.npy", step=1)["verdict"].startswith("unclear")
    print("volume check ok")


def test_mesh_side():
    import tifffile
    # a quarter-turn of a cylinder of radius 2000 about the axis (5000, 5000)
    H, W = 200, 300
    th = np.linspace(0.2, 1.4, W)[None, :].repeat(H, 0)
    zz = np.linspace(1000, 3000, H)[:, None].repeat(W, 1)
    X, Y = 5000 + 2000 * np.cos(th), 5000 + 2000 * np.sin(th)
    with tempfile.TemporaryDirectory() as d:
        for a, b in ((d + "/cw", (X, Y, zz)), (d + "/ccw", (X[:, ::-1], Y[:, ::-1], zz[:, ::-1]))):
            os.makedirs(a)
            for k, v in zip("xyz", b):
                tifffile.imwrite(f"{a}/{k}.tif", v.astype(np.float32))
        r1, r2 = check_mesh(d + "/cw", (5000, 5000)), check_mesh(d + "/ccw", (5000, 5000))
        assert r1["consistent"] and r2["consistent"]
        assert {r1["villa_normal_points"], r2["villa_normal_points"]} == {"outward", "inward"}, (r1, r2)
        assert r1["villa_normal_points"] != r1["grid_normal_points"]
        assert abs(abs(r1["radial_median"]) - 1) < 0.02
        far = check_mesh(d + "/cw", (5000 + 2000 * np.cos(0.8), 5000 + 2000 * np.sin(0.8)))  # axis on the sheet: must refuse
        assert not far["consistent"], far
        print("mesh check ok:", r1["villa_normal_points"], "/", r2["villa_normal_points"])
        print(explain_mesh(r2))


if __name__ == "__main__":
    test_paired_detects_real_gain_and_ignores_none()
    test_scoring_is_rank_based_and_refuses_bad_input()
    test_maps_direction()
    test_volume_order()
    test_mesh_side()
    print("ALL OK")

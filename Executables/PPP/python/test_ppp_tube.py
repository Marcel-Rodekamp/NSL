#!/usr/bin/env python3
"""Checks ppp_tube.py: nanotube tori, zone folding, the minimum-image Ohno V, symmetries and the written files.

    python test_ppp_tube.py            # prints the checks, exit code 1 on failure

Checked:
  a. sites per translational cell 364 / 436 / 508 for (6,5) / (7,5) / (7,6); (9,0) zigzag and (10,10) armchair build
     and pass the self-checks (eps = 2); a degenerate torus (one armchair cell, |T| = a) is rejected, and so is an
     indefinite V (eps = 1 on the 1-cell (9,0) torus, L = 0.43 nm)
  b. free-electron gap on the 1-cell torus (k = 0 grid point only): 0.3499 kappa (7,5), 0.3204 kappa (7,6); infinite
     tubes 0.3486 and 0.3194, reached by the torus gap at 20 cells and never undercut; (10,10) has a zero mode only for
     a number of cells divisible by 3
  c. smallest eigenvalue of the Ohno V of (7,5), U = 11.26 eV, kappa = 2.7 eV: 1.23 / 2.99 / 4.46 eV for eps = 1 / 1.5 / 2,
     for 1 and 3 cells (reference values from an earlier script with a_CC = 1.4203 A; tolerance 0.02 eV)
  d. translations a1, a2 and C2' are permutations that commute with the hopping matrix and V, the translations have
     the order of the torus group, C2' is an involution that swaps the sublattices
  e. twisted tori: (6,5) T' = a1 + 2 a2 (14 sites) and (7,5) T' = 3 a1 + a2 (16 sites) build with a symmetric positive
     definite explicit V; (7,5) has no valid 12- or 14-site torus (e.g. T' = 3 a1 + 3 a2 is rejected)
  f. the written yml parses with PyYAML (nions, positions, adjacency, the new keys); the hopping matrix and V rebuilt
     from it as NSL does agree with ppp_tube's; the symmetry file holds the permutations and Bloch vectors
  g. --potential: the matrix in the yml is V(r) of the json file at the minimum-image distances, on the 1-cell (7,5) torus
     and on a twisted one; an Ohno potential close to a softened Coulomb term; wrong entries and --U next to it are rejected
"""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_tube as pt  # noqa: E402

U_EV, KAPPA = 11.26, 2.7


def quiet_check(tube, V=None):
    """self-checks without the printed summary; returns the list of results. Default V: Ohno, eps = 2 (at eps = 1 the
    minimum-image V of short tori, L < ~1 nm, is indefinite, e.g. (9,0) with 1 or 2 cells, and the check refuses it)"""
    V = tube.interaction(U_EV, 2.0, KAPPA) if V is None else V
    return pt.self_check(tube, V, tube.bloch(), verbose=False)


def cycle_order(perm):
    """order of a permutation (lcm of its cycle lengths)"""
    seen, order = np.zeros(len(perm), bool), 1
    for s in range(len(perm)):
        length, t = 0, s
        while not seen[t]:
            seen[t], t, length = True, perm[t], length + 1
        if length:
            order = order * length // math.gcd(order, length)
    return order


def symmetry_devs(tube, V):
    K = tube.hopping_matrix()
    out = {}
    for name, P in (("a1", tube.translation(1, 0)), ("a2", tube.translation(0, 1)), ("C2'", tube.c2prime())):
        is_perm = np.array_equal(np.sort(P), np.arange(tube.Nx))
        out[name] = (is_perm, float(np.abs(K[np.ix_(P, P)] - K).max()), float(np.abs(V[np.ix_(P, P)] - V).max()), P)
    return out


def run(results):
    # a. site counts and builds
    for (n, m), expect in (((6, 5), 364), ((7, 5), 436), ((7, 6), 508)):
        t = pt.Tube(n, m)
        quiet_check(t)
        results[f"a ({n},{m}) sites per cell = {expect}"] = (t.Nx, t.Nx == expect)
    for (n, m), cells in (((9, 0), 1), ((10, 10), 2)):
        t = pt.Tube(n, m, cells=cells)
        quiet_check(t)
        results[f"a ({n},{m}) {cells} cell(s) builds, Nx = 4 N Nc/dR"] = (t.Nx, t.Nx == 4 * t.N * cells // t.dR)
    try:
        pt.Tube(10, 10, cells=1)
        results["a (10,10) 1 cell rejected (degenerate)"] = (0, False)
    except ValueError:
        results["a (10,10) 1 cell rejected (degenerate)"] = (1, True)
    try:
        t = pt.Tube(9, 0)
        quiet_check(t, t.interaction(U_EV, 1.0, KAPPA))
        results["a (9,0) 1 cell, eps = 1: indefinite V rejected"] = (0, False)
    except RuntimeError:
        results["a (9,0) 1 cell, eps = 1: indefinite V rejected"] = (1, True)

    # b. free-electron gaps
    for (n, m), g1, ginf in (((7, 5), 0.3499, 0.3486), ((7, 6), 0.3204, 0.3194)):
        gap1 = pt.Tube(n, m).free_gap()
        inf = pt.infinite_tube_gap(n, m)
        results[f"b ({n},{m}) gap, 1 cell = {g1}"] = (gap1, round(gap1, 4) == g1)
        results[f"b ({n},{m}) gap, infinite tube = {ginf}"] = (inf, round(inf, 4) == ginf)
        gaps = [pt.Tube(n, m, cells=c).free_gap() for c in (1, 2, 5, 10, 20)]
        results[f"b ({n},{m}) torus gap >= infinite, 20 cells within 1e-4"] = (
            gaps[-1] - inf, min(gaps) >= inf - 1e-12 and gaps[-1] - inf < 1e-4)
    zero = {c: pt.Tube(10, 10, cells=c).free_gap() < 1e-10 for c in (2, 3, 4, 5, 6)}
    results["b (10,10) zero mode iff cells % 3 == 0 (cells 2..6)"] = (
        sum(zero.values()), all(z == (c % 3 == 0) for c, z in zero.items()))

    # c. smallest eigenvalue of the Ohno V
    for cells in (1, 3):
        t = pt.Tube(7, 5, cells=cells)
        for eps, ref in ((1.0, 1.23), (1.5, 2.99), (2.0, 4.46)):
            w = float(np.linalg.eigvalsh(t.interaction(U_EV, eps, KAPPA)).min()) * KAPPA
            results[f"c (7,5) {cells} cell(s), eps = {eps}: min eig V = {ref} eV"] = (w, abs(w - ref) < 0.02)
        if cells == 1:
            w1 = float(np.linalg.eigvalsh(t.interaction(U_EV, 1.0, KAPPA)).min())
            results["c (7,5) eps = 1: min eig V = 0.46 kappa"] = (w1, abs(w1 - 0.46) < 0.01)

    # d. symmetries
    cases = [((7, 5), dict(cells=1)), ((7, 5), dict(cells=3)), ((9, 0), dict(cells=1)), ((10, 10), dict(cells=3)),
             ((6, 5), dict(torus=(1, 2)))]
    for (n, m), kw in cases:
        t = pt.Tube(n, m, **kw)
        V = t.interaction(U_EV, 1.0, KAPPA)
        devs = symmetry_devs(t, V)
        tag = f"d ({n},{m}) {kw}"
        results[f"{tag}: permutations, [P, K] = 0"] = (
            max(d[1] for d in devs.values()), all(d[0] and d[1] == 0 for d in devs.values()))
        results[f"{tag}: [P, V] = 0"] = (max(d[2] for d in devs.values()), all(d[2] < 1e-12 for d in devs.values()))
        o1, o2 = cycle_order(devs["a1"][3]), cycle_order(devs["a2"][3])
        results[f"{tag}: translation orders {o1}, {o2}"] = (
            o1, o1 == t.translation_order(1, 0) and o2 == t.translation_order(0, 1)
            and t.Ncell % o1 == 0 and t.Ncell % o2 == 0)
        C2 = devs["C2'"][3]
        results[f"{tag}: C2' involution, swaps sublattices"] = (
            0, np.array_equal(C2[C2], np.arange(t.Nx)) and np.all(t.sublattice[C2] != t.sublattice))
    results["d (7,5) 1 cell: a1 has order 218"] = (pt.Tube(7, 5).translation_order(1, 0),
                                                   pt.Tube(7, 5).translation_order(1, 0) == 218)

    # e. twisted tori with explicit V
    for (n, m), tor, nx in (((6, 5), (1, 2), 14), ((7, 5), (3, 1), 16)):
        t = pt.Tube(n, m, torus=tor)
        V = t.interaction(U_EV, 1.0, KAPPA)
        quiet_check(t, V)
        w = float(np.linalg.eigvalsh(V).min())
        results[f"e ({n},{m}) torus {tor}: {nx} sites, V symmetric positive definite"] = (
            w, t.Nx == nx and np.array_equal(V, V.T) and w > 0)
    try:
        pt.Tube(7, 5, torus=(3, 3))
        results["e (7,5) torus (3,3), 12 sites, rejected"] = (0, False)
    except ValueError:
        results["e (7,5) torus (3,3), 12 sites, rejected"] = (1, True)

    # f. written files
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "tube.yml")
        with contextlib.redirect_stderr(io.StringIO()):
            pt.main(["7", "5", "--dielectric", "2", "--block-size", "6", "-o", out])
        yml = yaml.safe_load(open(out))
        s, ppp = yml["system"], yml["PPP"]
        nx = s["nions"]
        adj = np.array(s["adjacency"])
        results["f yml: nions == len(positions) == 436"] = (nx, nx == len(s["positions"]) == 436)
        results["f yml: adjacency indices valid, 654 bonds"] = (
            len(adj), len(adj) == 654 and adj.min() >= 0 and adj.max() < nx and np.all(adj[:, 0] != adj[:, 1]))
        t = pt.Tube(7, 5)
        K = np.zeros((nx, nx))
        K[adj[:, 0], adj[:, 1]] = K[adj[:, 1], adj[:, 0]] = float(s["hopping"])
        results["f yml: hopping matrix = ppp_tube's"] = (0, np.array_equal(K, t.hopping_matrix()))
        Vy = pt.nsl_interaction(np.array(s["positions"]), ppp["periodic"], s["U"], ppp["hopping energy"],
                                ppp["length unit"], ppp["dielectric"], ppp["form"])
        Vt = t.interaction(U_EV, 2.0, KAPPA)
        results["f yml: V rebuilt from positions + periodic = ppp_tube's"] = (
            float(np.abs(Vy - Vt).max()), np.abs(Vy - Vt).max() < 1e-8)
        keys_ok = (ppp["form"] == "ohno" and abs(ppp["periodic"][0][2] - t.L / t.acc) < 1e-12
                   and yml["force scan"] == "blocked" and yml["force block size"] == 6 and yml["stability"] == "QR"
                   and yml["measurements"]["type"] == "eigenbasis" and yml["measurements"]["basis"] == "charge"
                   and yml["measurements"]["fermiWindow"] == {"below": 1, "above": 0}
                   and abs(yml["HMC"]["radial scale"] - 1 / math.sqrt(s["Nt"] * nx)) < 1e-15
                   and abs(s["U"] - U_EV / KAPPA) < 1e-15 and yml["Leapfrog"]["Fourier acceleration"] is True)
        results["f yml: PPP periodic, force scan, measurements, radial scale, U"] = (0, keys_ok)

        import h5py
        with h5py.File(os.path.join(tmp, "tube_symmetry.h5")) as f:
            W = f["bloch/vectors"][()]
            lam = -f["bloch/column_energy"][()]
            ok = (np.array_equal(f["translation_a1"][()], t.translation(1, 0))
                  and np.array_equal(f["translation_a2"][()], t.translation(0, 1))
                  and np.array_equal(f["C2prime"][()], t.c2prime())
                  and np.array_equal(f["lattice_index"][()], t.index)
                  and f["unrolled"].shape == (nx, 2) and f.attrs["Nx"] == nx and f.attrs["cells"] == 1
                  and set(np.unique(f["bloch/valley"][()])) == {-1, 1})
            dev = float(np.abs(t.hopping_matrix() @ W - W * lam).max())
        results["f symmetry file: permutations, lattice data, valleys"] = (0, ok)
        results["f symmetry file: Bloch vectors diagonalize K"] = (dev, dev < 1e-10)

        out2 = os.path.join(tmp, "tube_T.yml")
        with contextlib.redirect_stderr(io.StringIO()):
            pt.main(["6", "5", "--torus", "1", "2", "--no-symmetry", "-o", out2])
        y2 = yaml.safe_load(open(out2))
        V2 = np.array(y2["PPP"]["V"])
        results["f twisted yml: form explicit, V 14 x 14, V_xx = U, no symmetry file"] = (
            V2.shape[0], y2["PPP"]["form"] == "explicit" and V2.shape == (14, 14) and "periodic" not in y2["PPP"]
            and np.allclose(np.diag(V2), y2["system"]["U"], atol=0, rtol=1e-15)
            and not os.path.exists(os.path.join(tmp, "tube_T_symmetry.h5")))

        # g. V(r) from a json file
        pot = os.path.join(tmp, "V01.json")
        json.dump(dict(onsite=2.5, coulomb=[[1.8, 6.4]], gaussians=[[0.7, 8.0], [0.1, 16.0]], comment="test"), open(pot, "w"))
        formula = lambda r: (2.5 * (r == 0) + 1.8 / np.sqrt(r ** 2 + 6.4 ** 2) + 0.7 * np.exp(-r ** 2 / 128)   # noqa: E731
                             + 0.1 * np.exp(-r ** 2 / 512))
        for tag, argv, tube in (("(7,5), 1 cell", ["7", "5"], pt.Tube(7, 5)),
                                ("(6,5) torus (1,2)", ["6", "5", "--torus", "1", "2"], pt.Tube(6, 5, torus=(1, 2)))):
            out3 = os.path.join(tmp, "tube_V.yml")
            with contextlib.redirect_stderr(io.StringIO()):
                pt.main(argv + ["--potential", pot, "-o", out3])
            y3 = yaml.load(open(out3), getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            V3 = np.array(y3["PPP"]["V"])
            if tube.twisted:
                r = tube.image_distances()
            else:                                           # independent of ppp_tube's distances
                d = np.array(y3["system"]["positions"])[:, None] - np.array(y3["system"]["positions"])[None]
                d[..., 2] -= tube.L / tube.acc * np.round(d[..., 2] * tube.acc / tube.L)
                r = tube.acc * np.sqrt((d ** 2).sum(-1))
            dev = float(np.abs(V3 * KAPPA - formula(r)).max())
            results[f"g {tag}: V in the yml = V(r) of the file"] = (
                dev, dev < 1e-8 and y3["PPP"]["form"] == "explicit" and "periodic" not in y3["PPP"]
                and np.array_equal(V3, V3.T) and np.all(np.diag(V3) == y3["system"]["U"])
                and y3["fileIO"]["h5file"].startswith(tube.label() + "_V01_b24"))
            with h5py.File(os.path.join(tmp, "tube_V_symmetry.h5")) as f:
                P = f["translation_a1"][()]
                results[f"g {tag}: V commutes with the translations, symmetry file"] = (
                    float(np.abs(V3[np.ix_(P, P)] - V3).max()),
                    np.abs(V3[np.ix_(P, P)] - V3).max() < 1e-12 and f.attrs["form"] == "potential"
                    and abs(f.attrs["U"] - formula(np.zeros(1))[0]) < 1e-12)
        eps, soft = 2.0, pt.E2 / (U_EV * 2.0)               # Ohno: V(r) = (e^2/eps)/sqrt(r^2 + (e^2/(U eps))^2)
        json.dump(dict(coulomb=[[pt.E2 / eps, soft]]), open(pot, "w"))
        dev = float(np.abs(pt.Tube(7, 5).interaction(0, 0, KAPPA, potential=pt.read_potential(pot)[0]) - Vt).max())
        results["g Ohno written as a softened Coulomb term = form ohno"] = (dev, dev < 1e-12)
        rejected = 0
        for bad, extra in ((dict(onsite=1, gauss=[[1, 1]]), []), (dict(onsite=9), ["--U", "6"])):
            json.dump(bad, open(pot, "w"))
            try:
                pt.main(["6", "5", "--torus", "1", "2", "--potential", pot, "-o", out3] + extra)
            except SystemExit as e:
                rejected += isinstance(e.code, str)
        results["g unknown entry, and --U next to --potential, rejected"] = (rejected, rejected == 2)


def main():
    t0 = time.time()
    results = {}
    run(results)
    width = max(len(k) for k in results)
    bad = 0
    for k, (v, ok) in results.items():
        bad += not ok
        print(f"{k:{width}s}  {v:<10.4g}  {'ok' if ok else 'FAIL'}")
    print(f"{len(results) - bad} of {len(results)} checks passed ({time.time() - t0:.1f} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

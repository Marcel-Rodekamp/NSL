#!/usr/bin/env python3
"""Checks of the exact multi-fermion correlators (ppp_ed.multifermion_correlators) and the operator-set builder
(ppp_opset.py).

    python test_ppp_opset_ed.py            # prints the deviations, exit code 1 on failure

  a. ED correlators Tr[W^(Nt-tau) O_i W^tau O_j^+]/Tr W^Nt and one-point functions against brute-force traces of the
     transfer matrix W = e^{delta K} e^{-delta H_V} built in the full Fock space (4-site chain with a PPP tail, 256
     states), for 1- to 5-field operators on a complex window (charged, odd, all spins), every tau; once with every
     state kept (small beta) and once with the thermal truncation active (large beta, several tolerances)
  b. normal_order: the normal-ordered operator has the same Fock matrix as the original
  c. builder: every operator of every channel has the parities and the C eigenvalue of its channel (g(O) = p O,
     C(O) = c O as normal-ordered operators), the channels are linearly independent, and the point groups of a
     polyene (C2h: one generator on the sites), an eclipsed pi-dimer (two) and perylene (D2h: two in the plane);
     with degenerate levels (benzene), building on the symmetry-adapted window (adapted_window) gives the same
     channels and spans as building on the measured one, and nothing is rotated without degenerate levels
  d. three_point_ground (exact <O_i W^(T-tau) X W^tau O_j^+> from the ground state) against brute-force traces of W
     at large beta (thermal terms ~1e-12): two-point matrices, one-point functions, three-point functions and the
     identity-sink term, operators on a partial complex window, X a complex site-basis one-body operator plus a
     constant
  e. site insertions of ppp_reduce_three.py from three_point_ground on the butadiene dimer (two generators): the site
     densities n_i - 1 obey C3(site g(i)) = chi(g) C3(site i), the orbit projections give the C3 of their first site (and
     the identity-sink term for the vacuum channel), sum_i x_i n_i gives the dipole, <n_i - 1> = 0, and nothing connects sectors of the
     same C
"""

import os
import sys
from fractions import Fraction

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_ed  # noqa: E402
import ppp_geometry as geo  # noqa: E402
import ppp_opset as po  # noqa: E402
import ppp_reduce as r1  # noqa: E402
import ppp_wickn as wn  # noqa: E402
import test_ppp_wickn as tw  # noqa: E402

TOL = 1e-9


def chain_model(n=4, U=2.0, tail=0.6):
    K = tw.lattice("chain", n) * np.array([[1.0 if abs(i - j) != 1 else (1.1 if min(i, j) % 2 == 0 else 0.9)
                                            for j in range(n)] for i in range(n)])
    r = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]).astype(float)
    V = U / np.sqrt(1 + (r / tail) ** 2)
    return K, V


def brute_force(K, V, beta, Nt, ops, Vw):
    """C (n, n, Nt) and ex (2, n) from the full Fock-space transfer matrix"""
    n = len(K)
    fk = tw.Fock(K, np.full((2, n), 0.1), 0.1)                       # only its Fock operators are used
    nup = [fk.cd[x] @ fk.c[x] for x in range(n)]
    ndn = [fk.cd[n + x] @ fk.c[n + x] for x in range(n)]
    q = [nup[x] + ndn[x] - fk.I for x in range(n)]
    HV = 0.5 * sum(V[x, y] * q[x] @ q[y] for x in range(n) for y in range(n))
    Kh = sum(K[x, y] * (fk.cd[x] @ fk.c[y] + fk.cd[n + x] @ fk.c[n + y]) for x in range(n) for y in range(n)
             if K[x, y] != 0)
    d = beta / Nt
    W = sla.expm(d * Kh) @ sla.expm(-d * HV)
    Wp = [np.linalg.matrix_power(W, t) for t in range(Nt + 1)]
    Z = np.trace(Wp[Nt])
    X = [fk.op(o.dagger(), Vw) for o in ops]
    Y = [fk.op(o, Vw) for o in ops]
    C = np.array([[[np.trace(Wp[Nt - t] @ x @ Wp[t] @ y) / Z for t in range(Nt)] for y in Y] for x in X])
    ex = np.array([[np.trace(Wp[Nt] @ x) / Z for x in X], [np.trace(Wp[Nt] @ y) / Z for y in Y]])
    return C, ex, fk


def part_a(results):
    rng = np.random.default_rng(3)
    K, V = chain_model()
    n, m = len(K), 4
    Vw = tw.random_window(n, m, rng)
    for beta, Nt, tols in ((1.5, 6, (1e-30,)), (9.0, 18, (1e-8, 1e-13))):
        model = ppp_ed.PPP(K, V, beta, Nt)
        fock = ppp_ed.WindowFock(model, Vw)
        sets = tw.operator_sets(m)
        refs = {name: brute_force(K, V, beta, Nt, ops, Vw)[:2] for name, ops in sets.items()}
        for tol in tols:
            spec = ppp_ed.Spectrum(model, tol=tol)
            dev_c = dev_e = 0.0
            for name, ops in sets.items():
                C, ex, _ = ppp_ed.multifermion_correlators(spec, fock, ops)
                Cr, exr = refs[name]
                dev_c = max(dev_c, float(np.max(np.abs(C - Cr)) / max(np.max(np.abs(Cr)), 1e-300)))
                if ops[0].charge() == 0 and ops[0].sz2() == 0:
                    dev_e = max(dev_e, float(np.max(np.abs(ex - exr))))
            kept = sum(len(k) for k in spec.thermal.values())
            results[f"a beta={beta:g} Nt={Nt} tol={tol:g} ({kept} of 256 states): correlators, 1-5 fields"] = (
                dev_c, max(TOL, 50 * tol))
            results[f"a beta={beta:g} Nt={Nt} tol={tol:g}: one-point functions"] = (dev_e, max(TOL, 50 * tol))


def part_b(results):
    rng = np.random.default_rng(5)
    K, V = chain_model()
    Vw = tw.random_window(4, 4, rng)
    fk = tw.Fock(K, np.full((2, 4), 0.1), 0.1)
    dev = 0.0
    for ops in tw.operator_sets(4).values():
        for o in ops:
            no = po.normal_order(o)
            o2 = wn.Operator([(c, f) for f, c in no.items()])
            ref = fk.op(o, Vw)
            dev = max(dev, float(np.max(np.abs(fk.op(o2, Vw) - ref)) / max(np.max(np.abs(ref)), 1e-300)))
    results["b normal order keeps the operator"] = (dev, TOL)


class _Args:
    hopping, bridge_hopping, double_bond_hopping, single_bond_hopping = 1.0, None, 1.1, 0.9
    layers, layer_distance, slip, interlayer_hopping, length_unit = 1, 3.5, (0.0, 0.0), 0.0, 1.4


def _lattice(name, layers=1, t_perp=0.0):
    a = _Args()
    a.layers, a.interlayer_hopping = layers, t_perp
    st = geo.structure(name, a)
    n = len(st["pos"])
    K = np.zeros((n, n))
    for (i, j), h in zip(st["bonds"], st["hopping"]):
        K[i, j] = K[j, i] = h
    r = np.linalg.norm(st["pos"][:, None] - st["pos"][None], axis=-1)
    return K, 3.0 / np.sqrt(1 + (2.0 * r) ** 2), st["pos"]


def _vec_diff(a, b):
    keys = set(a) | set(b)
    return max((abs(a.get(k, 0) - b.get(k, 0)) for k in keys), default=0.0)


def part_c(results):
    for name, layers, t_perp, ngen in (("butadiene", 1, 0.0, 1), ("butadiene", 2, 0.125, 2), ("perylene", 1, 0.0, 2),
                                        ("octatetraene", 1, 0.0, 1)):
        K, V, pos = _lattice(name, layers, t_perp)
        gens = po.symmetry_generators(pos, K, V)
        results[f"c {name} x{layers}: {len(gens)} generators ({', '.join(g for g, _ in gens)}), expected {ngen}"] = (
            float(len(gens) != ngen), 0.5)
    K, V, pos = _lattice("butadiene", 2, 0.125)
    lam, W = np.linalg.eigh(K)
    Vw = W[:, ::-1]                                                 # lambda descending: eps ascending
    eps = -lam[::-1]
    channels, gens = po.build_channels(Vw, eps, pos, K, V, ("exciton", "tt"), (0, 1, 2), nmax=6)
    reps = [po.window_rep(Vw, perm) for _, perm in po.symmetry_generators(pos, K, V)]
    P = wn.window_ph_matrix(Vw, r1.sublattice(K))
    dev_p = dev_c = 0.0
    rank_ok = True
    for ch in channels.values():
        vecs = []
        for _, op, _ in ch["items"]:
            no = po.normal_order(op)
            for R, s in zip(reps, ch["parities"]):
                dev_p = max(dev_p, _vec_diff(po.normal_order(po.transform(op, R)),
                                             {k: (1 if s == "+" else -1) * v for k, v in no.items()}))
            if ch["C"]:
                dev_c = max(dev_c, _vec_diff(po.normal_order(wn.charge_conjugate(op, P)),
                                             {k: ch["C"] * v for k, v in no.items()}))
            vecs.append(no)
        keys = sorted(set().union(*vecs))
        M = np.array([[v.get(k, 0) for k in keys] for v in vecs])
        rank_ok &= np.linalg.matrix_rank(M, tol=1e-8) == len(vecs)
    results[f"c butadiene dimer: parities of {sum(len(c['items']) for c in channels.values())} operators "
            f"in {len(channels)} channels"] = (dev_p, TOL)
    results["c butadiene dimer: C eigenvalues"] = (dev_c, TOL)
    results["c butadiene dimer: operators of each channel linearly independent"] = (float(not rank_ok), 0.5)
    results["c butadiene dimer (no degenerate level): adapted_window is the identity"] = (
        float(not np.array_equal(po.adapted_window(Vw, eps, pos, K, V), np.eye(Vw.shape[1]))), 0.5)
    part_c_degenerate(results)


def part_c_degenerate(results):
    """benzene (levels +-1 twofold), every orbital, the degenerate levels scrambled as LAPACK may return them: the
    channels built on the symmetry-adapted window and rewritten in the measured orbitals have the same names, sizes,
    energies and spans as those built on the measured window directly, and the parities and C of their channels"""
    K, V, pos = _lattice("benzene")
    lam, W = np.linalg.eigh(K)
    Vw, eps = W[:, ::-1].copy(), -lam[::-1]
    rng = np.random.default_rng(3)
    for e in (-1.0, 1.0):
        idx = np.nonzero(np.abs(eps - e) < 1e-8)[0]
        Vw[:, idx] = Vw[:, idx] @ np.linalg.qr(rng.normal(size=(len(idx), len(idx))))[0]
    U = po.adapted_window(Vw, eps, pos, K, V)
    direct, _ = po.build_channels(Vw, eps, pos, K, V, nmax=200)
    raw, _ = po.build_channels(Vw @ U, eps, pos, K, V, nmax=200)
    adapted = po.in_measured_basis(raw, U)
    # the Wick engine on the adapted operators with blocks rotated by U (ppp_reduce_wick) = on the same operators
    # rewritten in the measured orbitals with the measured blocks: random blocks, three channels, three operators each
    Nt, src = 4, [0, 2]
    F, B, E = (rng.normal(size=sh) + 1j * rng.normal(size=sh) for sh in ((2, Nt, 6, 6), (2, Nt, 6, 6), (Nt, 6, 6)))
    rot_dev = 0.0
    for k in [k for k in sorted(raw) if "2S4" in k][:1] + [k for k in sorted(raw) if raw[k]["vacuum"]][:1] + \
            [k for k in sorted(raw) if k.startswith("q0_2S2")][:1]:
        oa = [op for _, op, _ in raw[k]["items"][:3]]
        om = [op for _, op, _ in adapted[k]["items"][:3]]
        Fr, Br, Er = wn.rotate_blocks(U, F, B, E)
        Ca = wn.correlator(wn.Plan(oa, oa), Fr, Br, Er, src)
        Cm = wn.correlator(wn.Plan(om, om), F, B, E, src)
        ea, em = wn.expectation(oa, Er), wn.expectation(om, E)
        rot_dev = max(rot_dev, np.max(np.abs(Ca - Cm)) / np.max(np.abs(Cm)),
                      np.max(np.abs(ea - em)) / max(np.max(np.abs(em)), 1.0))     # <O> = 0 outside the vacuum
    results["c benzene: Wick engine, adapted operators on rotated blocks = measured-orbital operators"] = (rot_dev, TOL)
    same = sorted(direct) == sorted(adapted) and all(
        len(direct[k]["items"]) == len(adapted[k]["items"])
        and np.allclose(np.sort(direct[k]["energies"]), np.sort(adapted[k]["energies"])) for k in direct)
    span_dev = 0
    for k in direct:
        vecs = [po.normal_order(op) for _, op, _ in direct[k]["items"] + adapted[k]["items"]]
        keys = sorted(set().union(*vecs))
        span_dev += np.linalg.matrix_rank(np.array([[v.get(x, 0) for x in keys] for v in vecs]), tol=1e-8) \
            - len(direct[k]["items"])
    reps = [po.window_rep(Vw, perm) for _, perm in po.symmetry_generators(pos, K, V)]
    P = wn.window_ph_matrix(Vw, r1.sublattice(K))
    dev_p = dev_c = 0.0
    for ch in adapted.values():
        for _, op, _ in ch["items"]:
            no = po.normal_order(op)
            for R, s in zip(reps, ch["parities"]):
                dev_p = max(dev_p, _vec_diff(po.normal_order(po.transform(op, R)),
                                             {k: (1 if s == "+" else -1) * v for k, v in no.items()}))
            if ch["C"]:
                dev_c = max(dev_c, _vec_diff(po.normal_order(wn.charge_conjugate(op, P)),
                                             {k: ch["C"] * v for k, v in no.items()}))
    results["c benzene, degenerate levels: adapted_window is not the identity"] = (
        float(np.array_equal(U, np.eye(len(U)))), 0.5)
    results[f"c benzene: adapted and direct channels alike ({len(direct)} channels: names, sizes, energies)"] = (
        float(not same), 0.5)
    results["c benzene: adapted and direct channels span the same operators"] = (float(span_dev), 0.5)
    results[f"c benzene: parities of {sum(len(c['items']) for c in adapted.values())} adapted operators "
            "(measured orbitals)"] = (dev_p, TOL)
    results["c benzene: C eigenvalues of the adapted operators"] = (dev_c, TOL)


def part_d(results):
    rng = np.random.default_rng(11)
    K, V = chain_model()
    n, m, beta, Nt, Ts, n_two = len(K), 3, 40.0, 80, [2, 5], 6
    Vw = tw.random_window(n, m, rng)
    sets = tw.operator_sets(m)
    sinks = sets["4-field 1TT"] + sets["2-field exciton singlet"][:1]
    sources = sets["2-field exciton singlet"] + sets["2-field exciton triplet M=0"][:1]
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    xop = tw.wn.Operator([(A[x, y], ((1, s_, x), (0, s_, y))) for x in range(n) for y in range(n) for s_ in (0, 1)])
    const = 0.3 - 0.2j
    model = ppp_ed.PPP(K, V, beta, Nt)
    ex = ppp_ed.three_point_ground(model, ppp_ed.WindowFock(model, Vw), sinks, sources,
                                   ppp_ed.WindowFock(model, np.eye(n)), [xop], [const], Ts, n_two)
    _, _, fk = brute_force(K, V, 1.0, 1, sinks[:1], Vw)
    nup = [fk.cd[x] @ fk.c[x] for x in range(n)]
    ndn = [fk.cd[n + x] @ fk.c[n + x] for x in range(n)]
    q = [nup[x] + ndn[x] - fk.I for x in range(n)]
    HV = 0.5 * sum(V[x, y] * q[x] @ q[y] for x in range(n) for y in range(n))
    Kh = sum(K[x, y] * (fk.cd[x] @ fk.c[y] + fk.cd[n + x] @ fk.c[n + y]) for x in range(n) for y in range(n)
             if K[x, y] != 0)
    d = beta / Nt
    W = sla.expm(d * Kh) @ sla.expm(-d * HV)
    Wp = {t: np.linalg.matrix_power(W, t) for t in set(range(Nt + 1))}
    Z = np.trace(Wp[Nt])
    tr = lambda *Ms: np.trace(np.linalg.multi_dot(Ms)) / Z
    X = fk.op(xop, np.eye(n)) + const * fk.I
    dev = {}
    for key, ops in (("sink", sinks), ("source", sources)):
        Os = [fk.op(o.dagger(), Vw) for o in ops]
        Ys = [fk.op(o, Vw) for o in ops]
        C2 = np.array([[[tr(Wp[Nt - t], Oi, Wp[t], Yk) for k, Yk in enumerate(Ys)] for Oi in Os] for t in range(n_two)])
        e1 = np.array([[tr(Wp[Nt], Oi) for Oi in Os], [tr(Wp[Nt], Yk) for Yk in Ys]])
        dev["two-point"] = max(dev.get("two-point", 0.0), float(np.max(np.abs(C2 - ex[f"c2_{key}"])) / np.max(np.abs(C2))))
        dev["one-point"] = max(dev.get("one-point", 0.0), float(np.max(np.abs(e1 - ex[f"ex_{key}"]))))
    Os = [fk.op(o.dagger(), Vw) for o in sinks]
    Ys = [fk.op(o, Vw) for o in sources]
    C3 = np.zeros_like(ex["c3"])
    XO = np.zeros_like(ex["xo"])
    for iT, T in enumerate(Ts):
        for tau in range(1, T):
            for j, Yj in enumerate(Ys):
                XO[0, j, iT, tau] = tr(Wp[Nt - tau], X, Wp[tau], Yj)
                for i, Oi in enumerate(Os):
                    C3[i, 0, j, iT, tau] = tr(Wp[Nt - T], Oi, Wp[T - tau], X, Wp[tau], Yj)
    dev["three-point"] = float(np.max(np.abs(C3 - ex["c3"])) / np.max(np.abs(C3)))
    dev["identity sink <X W^tau O^+>"] = float(np.max(np.abs(XO - ex["xo"])) / np.max(np.abs(XO)))
    dev["<X>"] = float(abs(tr(Wp[Nt], X) - ex["ox"][0]))
    for k, v in dev.items():
        results[f"d three_point_ground, beta={beta:g} Nt={Nt}: {k}"] = (v, 1e-9)


def part_e(results):
    """site insertions of ppp_reduce_three (site_<i> = n_i - 1, orbit_<i> its projection) from the exact
    three_point_ground on the butadiene dimer (two generators, two orbits of four sites)"""
    import tempfile
    import ppp_reduce_three as r3
    K, V, pos = _lattice("butadiene", 2, 0.125)
    n = len(K)
    lam, W = np.linalg.eigh(K)
    Vw, eps = W[:, ::-1], -lam[::-1]
    channels, gens = po.build_channels(Vw, eps, pos, K, V, ("exciton", "tt"), (0,), nmax=3)
    model = ppp_ed.PPP(K, V, 8.0, 16)
    Ts, n_two = [3, 5], 4
    source = "q0_2S0_2M0_p-+_C-"
    sinks = ["q0_2S0_2M0_p++_C+", "q0_2S0_2M0_p+-_C+", "q0_2S0_2M0_p-+_C-"]   # vacuum channel, another C+, same C
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ops.h5")
        po.write(path, channels, gens, Vw)
        sectors, _, Vops = wn.load_operator_set(path)
        fock, xfock = ppp_ed.WindowFock(model, Vops), ppp_ed.WindowFock(model, np.eye(n))
        for sink in sinks:
            group = r3.parity_group(pos, K, V, path, sink, source)
            ins = r3.site_insertions(pos, True, [], n, range(n), group)
            names = [x for x, _, _ in ins]
            xops = [wn.Operator([(A[x, y], ((1, s_, x), (0, s_, y))) for x in range(n) for y in range(n)
                                 for s_ in (0, 1) if A[x, y] != 0]) for _, A, _ in ins]
            ex = ppp_ed.three_point_ground(model, fock, sectors[sink][1], sectors[source][1], xfock, xops,
                                           [c for _, _, c in ins], Ts, n_two)
            c3, xo = ex["c3"], ex["xo"]
            k = {x: names.index(x) for x in names}
            scale = max(float(np.max(np.abs(c3[:, k[f"site_{i}"]]))) for i in range(n))
            tag = f"e {sink} <- {source}"
            if sink.endswith("_C-"):     # n_i - 1 is C-odd: nothing between sectors of the same C
                results[f"{tag}: site matrix elements vanish (C), relative to the C+ sink"] = (
                    scale / results.pop("_scale"), 1e-9)
                continue
            results["_scale"] = scale
            dev_g = max(float(np.max(np.abs(c3[:, k[f"site_{perm[i]}"]] - chi * c3[:, k[f"site_{i}"]])))
                        for perm, chi in group for i in range(n)) / scale
            orbits = [x for x in names if x.startswith("orbit_")]
            dev_o = max(float(np.max(np.abs(c3[:, k[o]] - c3[:, k["site_" + o[6:]]]))) for o in orbits) / scale
            dev_xo = max(float(np.max(np.abs(xo[k[o]] - xo[k["site_" + o[6:]]]))) for o in orbits)
            r = pos - pos.mean(axis=0)
            dev_d = float(np.max(np.abs(sum(r[i, 0] * c3[:, k[f"site_{i}"]] for i in range(n))
                                        - c3[:, k["dipole_x"]]))) / scale
            results[f"{tag}: C3(site g(i)) = chi(g) C3(site i), {len(group)} elements"] = (dev_g, 1e-9)
            results[f"{tag}: C3(orbit i) = C3(site i), {len(orbits)} orbits"] = (dev_o, 1e-9)
            if sink == sinks[0]:      # the vacuum term belongs to the vacuum channel (elsewhere <O_i> = 0)
                results[f"{tag}: identity-sink term <X W^tau O^+>, orbit = site"] = (dev_xo, 1e-9)
            results[f"{tag}: sum_i x_i C3(site i) = C3(dipole_x)"] = (dev_d, 1e-9)
            results[f"{tag}: <n_i - 1> = 0 (half filling)"] = (
                float(max(abs(ex["ox"][k[f"site_{i}"]]) for i in range(n))), 1e-9)
            results[f"{tag}: signal present (max |C3(site)| > 1e-6)"] = (float(scale < 1e-6), 0.5)


def main():
    results = {}
    part_e(results)
    part_d(results)
    part_b(results)
    part_c(results)
    part_a(results)
    ok = True
    for k, (dev, tol) in results.items():
        flag = "ok" if dev <= tol else "FAIL"
        ok &= dev <= tol
        print(f"{flag:4s} {dev:9.2e}  {k}")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

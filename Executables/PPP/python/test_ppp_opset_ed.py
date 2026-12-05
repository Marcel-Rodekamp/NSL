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
     polyene (C2h: one generator on the sites), an eclipsed pi-dimer (two) and perylene (D2h: two in the plane)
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


def main():
    results = {}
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

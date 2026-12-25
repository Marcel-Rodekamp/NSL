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
  d. translations (ppp_opset --symmetry) on the 10-site (7,6) twisted torus with the trion families: momentum,
     C2' and C labels of every operator, charge and spin of the trions, trion and carrier channels shared, hole
     operators of the occupied and particle operators of the empty orbitals only, each exactly once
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
    """d. translations (--symmetry) and the trion families on the 10-site (7,6) twisted torus of ppp_tube.py, window
    HOMO-1 .. LUMO+1: every operator of every channel is an eigen-operator of the translations a1, a2 with the phase
    of its momentum label, of C2' with its parity where k = -k, and of C with its eigenvalue; the trion channels have
    charge -1 (X+) / +1 (X-) and S = 1/2 and share their channels with the single carriers of the same momentum"""
    import ppp_tube
    tube = ppp_tube.Tube(7, 6, torus=(2, 1))
    K = tube.hopping_matrix()
    V = 2.0 * np.eye(len(K)) + 0.6 * K + 0.1 * K @ K              # invariant under every symmetry of the lattice
    trans = [(n, tube.translation(*d), tube.translation_order(*d)) for n, d in (("a1", (1, 0)), ("a2", (0, 1)))]
    invol = [("C2'", tube.c2prime())]
    lam, W = np.linalg.eigh(K)
    eps_all = -lam
    lev = np.unique(np.round(eps_all, 8))
    keep = set(lev[lev < 0][-2:]) | set(lev[lev > 0][:2])
    sel = [a for a in range(len(K)) if np.round(eps_all[a], 8) in keep]
    U, _ = po.momentum_window(W[:, sel], eps_all[sel], trans)
    Vw, eps = W[:, sel] @ U, eps_all[sel]
    channels, _ = po.build_channels(Vw, eps, None, K, V, families=("exciton", "hole", "particle", "trion+", "trion-"),
                                    spins=(0, 1), nmax=64, symmetry=(trans, invol))
    reps = [po.window_rep(Vw, perm) for _, perm, _ in trans]
    Rc2 = po.window_rep(Vw, invol[0][1])
    P = wn.window_ph_matrix(Vw, r1.sublattice(K))
    dev_k = dev_p = dev_c = 0.0
    n_par = n_c = bad = shared = n_ops = 0
    carriers = {"hole": [], "particle": []}
    for name, ch in channels.items():
        for _, op, twoS in ch["items"]:
            n_ops += 1
            no = po.normal_order(op)
            for R, k, (_, _, o) in zip(reps, ch["momentum"], trans):
                ph = np.exp(2j * np.pi * k / o)
                dev_k = max(dev_k, _vec_diff(po.normal_order(po.transform(op, R)), {x: ph * v for x, v in no.items()}))
            if "_p" in name:
                n_par += 1
                s = 1 if ch["parities"] == "+" else -1
                dev_p = max(dev_p, _vec_diff(po.normal_order(po.transform(op, Rc2)), {x: s * v for x, v in no.items()}))
            if ch["C"]:
                n_c += 1
                dev_c = max(dev_c, _vec_diff(po.normal_order(wn.charge_conjugate(op, P)),
                                             {x: ch["C"] * v for x, v in no.items()}))
        for f_, (_, op, twoS) in zip(ch["families"], ch["items"]):
            if f_ in ("trion+", "trion-"):
                bad += int(op.charge() != (-1 if f_ == "trion+" else 1) or twoS != 1)
            if f_ in carriers:
                carriers[f_] += sorted({a for _, fields in op.terms for _, _, a in fields})
        fams = set(ch["families"])
        shared += int(bool(fams & {"trion+"}) and "hole" in fams) + int(bool(fams & {"trion-"}) and "particle" in fams)
    results[f"d torus: momenta of {n_ops} operators in {len(channels)} channels (a1, a2 phases)"] = (dev_k, TOL)
    results[f"d torus: C2' parities of the {n_par} operators at k = -k"] = (dev_p if n_par else 1.0, TOL)
    results[f"d torus: C eigenvalues of {n_c} neutral operators"] = (dev_c if n_c else 1.0, TOL)
    results["d torus: trion operators have charge -/+1 and S = 1/2"] = (float(bad), 0.5)
    results[f"d torus: trion channels shared with the single carrier of the same k ({shared})"] = (
        float(shared == 0), 0.5)
    want = {"hole": [a for a in range(len(eps)) if eps[a] < 0], "particle": [a for a in range(len(eps)) if eps[a] > 0]}
    results[f"d torus: holes in the {len(want['hole'])} occupied, particles in the {len(want['particle'])} empty orbitals"] = (
        float(any(sorted(carriers[k]) != want[k] for k in want)), 0.5)


def main():
    results = {}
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

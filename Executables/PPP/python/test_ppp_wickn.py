#!/usr/bin/env python3
"""Checks ppp_wickn.py against exact Fock-space traces for fixed auxiliary fields.

    python test_ppp_wickn.py [SECTIONS]    # prints the deviations, exit code 1 on failure
                                           # SECTIONS, e.g. "a" or "bcd": only these of the list below (default: all)

For a fixed field the transfer matrices of NSL's HubbardExp fermion matrix (ppp_ed.fermion_matrix) are exponentials
of fermion bilinears, so every correlator of a small lattice (4 sites, both spins, 256 states) can be computed exactly in
Fock space, including sinks that wrap around the time boundary, and compared with the determinant formula of
ppp_wickn evaluated on window-projected blocks of G = M^-1. Checked:
  a. correlators of 1- to 5-field operators (4-site chain and a non-bipartite 4-site lattice) (one-body, excitons, pp/hh, trions, triplet pairs, a 5-field operator),
     every source time and tau (tau = 0 and wrapped sinks included), complex windows and complex fields;
     one-point functions <O>, <O^+>
  b. builders: spin tensors ([S_z, O] = M O, [S_+-, O_M] = sqrt(S(S+1) - M(M+-1)) O_{M+-1}), and cross-correlators
     between different (S, M) vanish on every configuration
  c. regression against ppp_wick (exciton singlet and triplet, pp, hh)
  d. charge conjugation: <C(X) C(Y)>[phi] = <X Y>[-phi] on a bipartite chain, and C(C(O)) = +-O
  e. the disconnected part: factorised correlator = source estimate from one_point; disconnected_shift
  f. three-point functions <O_i(s + T) X(s + tau) O_j^+(s)> (one-body X plus a constant, every 0 < tau < T, wrapped
     sinks, sinks and sources of different operator lists, sources on every and on every second slice)
  g. source operators whose carriers see the field of their time slice (correlator_dressed, one_point_dressed): every
     operator of a., every source time and tau, against the exact traces with the dressed operator of each time slice
  h. every time slice as a source: the blocks and correlators from the datasets allTimeSources of the propagator program
     (pairs of times at most T_max slices apart; ppp_reduce_wick.all_time_blocks), and ppp_reduce_wick.py
     --all-time-sources on small ensemble files: other sources for the tau in between in all configurations, in none,
     without dressed vectors, and in some configurations only
"""

import contextlib
import io
import os
import sys
import tempfile
from fractions import Fraction

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_ed  # noqa: E402
import ppp_wick  # noqa: E402
import ppp_wickn as wn  # noqa: E402

TOL = 1e-10
HALF = Fraction(1, 2)


class Fock:
    """exact Fock space of n sites, both spins (modes (x, up) = x, (x, down) = n + x), for one field phi (Nt, n)"""

    def __init__(self, K, phi, delta):
        n = K.shape[0]
        Nt = phi.shape[0]
        self.n, self.Nt = n, Nt
        m, dim = 2 * n, 2 ** (2 * n)
        sm, Z2, I2 = np.array([[0, 1], [0, 0]]), np.diag([1, -1]), np.eye(2)

        def ann(j):
            ops = [Z2] * j + [sm] + [I2] * (m - j - 1)
            out = ops[0]
            for o in ops[1:]:
                out = np.kron(out, o)
            return out.astype(complex)

        self.c = [ann(j) for j in range(m)]
        self.cd = [x.conj().T for x in self.c]
        self.I = np.eye(dim, dtype=complex)

        def bil(A):
            return sum(A[x, y] * (self.cd[x] @ self.c[y] + self.cd[n + x] @ self.c[n + y])
                       for x in range(n) for y in range(n) if A[x, y] != 0)

        eK = sla.expm(bil(delta * K))
        T = [eK @ sla.expm(bil(np.diag(1j * phi[(t - 1) % Nt]))) for t in range(Nt)]
        self.prefix = [self.I]
        for t in range(1, Nt + 1):
            self.prefix.append(T[t % Nt] @ self.prefix[-1])
        self.inv = [np.linalg.inv(p) for p in self.prefix]
        self.Z = np.trace(self.prefix[Nt])
        G = np.linalg.inv(ppp_ed.fermion_matrix(K, phi, delta, "particle"))
        self.G = G.reshape(Nt, n, Nt, n)

    def op(self, operator, V):
        """Fock matrix of an Operator on the window V"""
        n = self.n
        out = np.zeros_like(self.I)
        for coef, fields in operator.terms:
            mat = coef * self.I
            for d, s, a in fields:
                if d:
                    f = sum(V[x, a] * self.cd[x + n * s] for x in range(n))
                else:
                    f = sum(np.conj(V[x, a]) * self.c[x + n * s] for x in range(n))
                mat = mat @ f
            out = out + mat
        return out

    def op_dressed(self, operator, V, d, delta):
        """Fock matrix of d/da Operator(a) at a = 0: one field at a time is multiplied, site by site, by i d(x) / delta
        (creators) or -i d(x) / delta (annihilators), the others stay as they are"""
        n = self.n
        out = np.zeros_like(self.I)
        for coef, fields in operator.terms:
            for k in range(len(fields)):
                mat = coef * self.I
                for j, (dag, s, a) in enumerate(fields):
                    w = (1j if dag else -1j) * d / delta if j == k else np.ones(n)
                    if dag:
                        mat = mat @ sum(V[x, a] * w[x] * self.cd[x + n * s] for x in range(n))
                    else:
                        mat = mat @ sum(np.conj(V[x, a]) * w[x] * self.c[x + n * s] for x in range(n))
                out = out + mat
        return out

    def commutator(self, Y, d, delta):
        """(i / delta) [sum_x d(x) (n_x,up + n_x,down), Y]: the same as op_dressed for the Fock matrix Y of an operator,
        because [n_x, c^+_x] = c^+_x and [n_x, c_x] = -c_x (n_x is diagonal in the occupation basis)"""
        q = sum(d[x % self.n] * np.real(np.diagonal(self.cd[x] @ self.c[x])) for x in range(2 * self.n))
        return (1j / delta) * (q[:, None] - q[None, :]) * Y

    def corr(self, X, Y, s, tau):
        """physical <X(s + tau) Y(s)> (cyclic trace; sink wraps for s + tau >= Nt)"""
        Nt, P, Pi = self.Nt, self.prefix, self.inv
        t = s + tau
        if tau == 0:
            return np.trace(P[Nt] @ Pi[s] @ X @ Y @ P[s]) / self.Z
        if t < Nt:
            return np.trace(P[Nt] @ Pi[t] @ X @ P[t] @ Pi[s] @ Y @ P[s]) / self.Z
        t -= Nt
        return np.trace(X @ P[t] @ P[Nt] @ Pi[s] @ Y @ P[s] @ Pi[t]) / self.Z

    def segment(self, a, b):
        """transfer matrices from time a to time b, 0 <= a <= b <= a + Nt, a < Nt (b >= Nt: across the boundary)"""
        Nt, P, Pi = self.Nt, self.prefix, self.inv
        if b <= Nt:
            return P[b] @ Pi[a]
        return P[b - Nt] @ P[Nt] @ Pi[a]

    def corr3(self, X, Y, W, s, tau, T):
        """physical <X(s + T) Y(s + tau) W(s)> for 0 < tau < T < Nt (cyclic trace; times mod Nt)"""
        Nt = self.Nt
        t1, t2 = s + tau, s + T
        # the cyclic trace starting at the latest time below Nt avoids segments that start beyond the boundary
        if t2 < Nt:
            return np.trace(self.segment(t2, s + Nt) @ X @ self.segment(t1, t2) @ Y @ self.segment(s, t1) @ W) / self.Z
        if t1 < Nt:
            return np.trace(self.segment(t1, t2) @ Y @ self.segment(s, t1) @ W @ self.segment(t2 - Nt, s) @ X) / self.Z
        return np.trace(self.segment(s, t1) @ W @ self.segment(t2 - Nt, s) @ X @ self.segment(t1 - Nt, t2 - Nt) @ Y) / self.Z

    def expect(self, X):
        """<X(t)> averaged over t"""
        return np.mean([np.trace(self.prefix[self.Nt] @ self.inv[t] @ X @ self.prefix[t]) / self.Z
                        for t in range(self.Nt)])


def rel(a, b):
    """relative deviation; absolute when the reference vanishes (an operator that is zero by the Pauli principle,
    e.g. two holes of equal spin in one orbital when a small window makes two orbital indices coincide)"""
    a, b = np.asarray(a), np.asarray(b)
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / (scale if scale > 1e-12 else 1.0))


def lattice(kind, n):
    K = np.zeros((n, n))
    for i in range(n - 1):
        K[i, i + 1] = K[i + 1, i] = 1.0
    if kind == "ring":
        K[0, n - 1] = K[n - 1, 0] = 1.0
    if kind == "triangle":                       # chain plus a diagonal bond: not bipartite
        K[0, 2] = K[2, 0] = 0.7
    return K


def engine_vs_fock(fk, V, sinks, sources_ops, src_times):
    F, B, E = wn.blocks_from_G(fk.G, V, src_times)
    C = wn.correlator(wn.Plan(sinks, sources_ops), F, B, E, src_times, average=False)
    ref = np.zeros_like(C)
    Xs = [fk.op(o.dagger(), V) for o in sinks]
    Ys = [fk.op(o, V) for o in sources_ops]
    for i, X in enumerate(Xs):
        for j, Y in enumerate(Ys):
            for k, s in enumerate(src_times):
                for tau in range(fk.Nt):
                    ref[i, j, k, tau] = fk.corr(X, Y, s, tau)
    return rel(C, ref), float(np.max(np.abs(ref)))


def operator_sets(m):
    """dict name -> list of operators (source form) on a window of m >= 3 orbitals, each list of one sector"""
    c0, c1, v0, v1 = 0, 1, 2, m - 1
    M0, Mh, M1 = Fraction(0), HALF, Fraction(1)
    return {
        "1-field particle (S=1/2, M=1/2)": [wn.creator_spinor(c0)[Mh], wn.creator_spinor(c1)[Mh]],
        "1-field hole (S=1/2, M=-1/2)": [wn.annihilator_spinor(v0)[-Mh], wn.annihilator_spinor(v1)[-Mh]],
        "2-field exciton singlet": [wn.exciton(c0, v0, 0)[M0], wn.exciton(c1, v1, 0)[M0], wn.exciton(c0, v1, 0)[M0]],
        "2-field exciton triplet M=0": [wn.exciton(c0, v0, 1)[M0], wn.exciton(c1, v0, 1)[M0]],
        "2-field exciton triplet M=1": [wn.exciton(c0, v0, 1)[M1], wn.exciton(c1, v1, 1)[M1]],
        "2-field pp singlet": [wn.pair(c0, c1, 0)[M0], wn.pair(c0, c0, 0)[M0]],
        "2-field hh triplet M=-1": [wn.pair(v0, v1, 1, "hh")[-M1]],
        "3-field trion X+ (S=1/2)": [wn.trion(c0, v0, v1, HALF, 0, -1)[Mh], wn.trion(c0, v1, v0, HALF, 1, -1)[Mh]],
        "3-field trion X- (S=1/2)": [wn.trion(c0, v0, c1, HALF, 0, +1)[Mh], wn.trion(c1, v0, c0, HALF, 1, +1)[Mh]],
        "3-field quartet (S=3/2, M=1/2)": [wn.trion(c0, v0, v1, Fraction(3, 2), 1, -1)[Mh]],
        "1+3-field hole and X+ (S=1/2, M=1/2)": [wn.annihilator_spinor(v1)[Mh], wn.trion(c0, v0, v1, HALF, 0, -1)[Mh],
                                                 wn.trion(c1, v0, v1, HALF, 1, -1)[Mh]],
        "4-field 1TT": [wn.triplet_pair(c0, v0, c1, v1, 0)[M0], wn.triplet_pair(c0, v1, c1, v0, 0)[M0]],
        "4-field 5TT M=0": [wn.triplet_pair(c0, v0, c1, v1, 2)[M0]],
        "4-field 3TT M=1": [wn.triplet_pair(c0, v0, c1, v1, 1)[M1]],
        "5-field [3TT x c+]^(1/2)": [wn.couple(wn.triplet_pair(c0, v0, c1, v1, 1), wn.creator_spinor(c1), HALF)[Mh]],
    }


def random_window(n, m, rng):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return Q[:, :m]


def check_a(results, rng):
    # a. exact traces: complex fields, complex windows, chain and ring, all sources and tau
    for kind, n, Nt, m in (("chain", 4, 6, 3), ("triangle", 4, 5, 4)):
        phi = rng.normal(0.0, 0.7, (Nt, n)) + 1j * rng.normal(0.0, 0.2, (Nt, n))
        fk = Fock(lattice(kind, n), phi, 0.35)
        V = random_window(n, m, rng)
        src = list(range(Nt))
        for name, ops in operator_sets(m).items():
            dev, scale = engine_vs_fock(fk, V, ops, ops, src)
            results[f"a {kind}{n} {name}"] = dev
        # one-point functions of operators with the vacuum's quantum numbers (and of others: zero)
        ops = operator_sets(m)["2-field exciton singlet"] + operator_sets(m)["4-field 1TT"]
        F, B, E = wn.blocks_from_G(fk.G, V, src)
        ex = wn.expectation(ops, E)
        ref = np.array([[fk.expect(fk.op(o.dagger(), V)) for o in ops], [fk.expect(fk.op(o, V)) for o in ops]])
        results[f"a {kind}{n} one-point functions"] = rel(ex, ref)


def check_b(results, rng):
    # b. spin tensors of the builders, and no mixing of different (S, M)
    n, m = 4, 4
    fk = Fock(lattice("chain", n), rng.normal(0.0, 0.7, (5, n)), 0.35)
    V = random_window(n, m, rng)
    Sz = 0.5 * sum(fk.cd[x] @ fk.c[x] - fk.cd[n + x] @ fk.c[n + x] for x in range(n))
    Sp = sum(fk.cd[x] @ fk.c[n + x] for x in range(n))
    Sm = Sp.conj().T
    multiplets = {"exciton S=0": wn.exciton(0, 2, 0), "exciton S=1": wn.exciton(0, 2, 1),
                  "hh S=1": wn.pair(2, 3, 1, "hh"), "pp S=0": wn.pair(0, 1, 0),
                  "trion X+ S=1/2": wn.trion(0, 2, 3, HALF, 1, -1), "quartet S=3/2": wn.trion(0, 2, 3, Fraction(3, 2), 1, -1),
                  "1TT": wn.triplet_pair(0, 2, 1, 3, 0), "3TT": wn.triplet_pair(0, 2, 1, 3, 1),
                  "5TT": wn.triplet_pair(0, 2, 1, 3, 2)}
    dev = 0.0
    for name, mult in multiplets.items():
        S = mult.S
        mats = {M: fk.op(o, V) for M, o in mult.items()}
        scale = max(np.max(np.abs(x)) for x in mats.values())
        for M, X in mats.items():
            dev = max(dev, np.max(np.abs(Sz @ X - X @ Sz - float(M) * X)) / scale)
            if M + 1 in mats:
                dev = max(dev, np.max(np.abs(Sp @ X - X @ Sp - np.sqrt(float(S * (S + 1) - M * (M + 1))) * mats[M + 1])) / scale)
            else:
                dev = max(dev, np.max(np.abs(Sp @ X - X @ Sp)) / scale)
            if M - 1 in mats:
                dev = max(dev, np.max(np.abs(Sm @ X - X @ Sm - np.sqrt(float(S * (S + 1) - M * (M - 1))) * mats[M - 1])) / scale)
    results["b spin tensors ([S_z], [S_+], [S_-]) of all builders"] = dev
    src = [0, 3]
    F, B, E = wn.blocks_from_G(fk.G, V, src)
    mixed = [wn.triplet_pair(0, 2, 1, 3, 0)[Fraction(0)], wn.triplet_pair(0, 2, 1, 3, 2)[Fraction(0)],
             wn.triplet_pair(0, 2, 1, 3, 1)[Fraction(0)]]
    C = wn.correlator(wn.Plan(mixed, mixed), F, B, E, src, average=False)
    off = np.abs(C[[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]).max() / np.abs(C).max()
    results["b TT with S = 0, 2, 1 (M = 0) do not mix per configuration"] = float(off)


def check_c(results, rng):
    # c. regression against ppp_wick (window = all sites, real orbitals)
    n, Nt = 4, 6
    fk = Fock(lattice("chain", n), rng.normal(0.0, 0.7, (Nt, n)), 0.35)
    V = np.eye(n)
    src = [0, 2, 5]
    F, B, E = wn.blocks_from_G(fk.G, V, src)
    A1, A2 = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    sing = lambda A: wn.Operator(                                      # noqa: E731
        [(A[x, y] / np.sqrt(2), ((1, s, x), (0, s, y))) for x in range(n) for y in range(n) for s in (0, 1)])
    trip = lambda A: wn.Operator([(A[x, y], ((1, 0, x), (0, 1, y))) for x in range(n) for y in range(n)])   # noqa: E731
    Bs = ppp_wick.pair_matrix(rng.normal(size=n), rng.normal(size=n), +1)
    ppop = wn.Operator([(Bs[x, y], ((1, 0, x), (1, 1, y))) for x in range(n) for y in range(n)])
    hhop = wn.Operator([(Bs[x, y], ((0, 0, x), (0, 1, y))) for x in range(n) for y in range(n)])
    Cs = wn.correlator(wn.Plan([sing(A1), sing(A2)], [sing(A1), sing(A2)]), F, B, E, src, average=False)
    Ct = wn.correlator(wn.Plan([trip(A1), trip(A2)], [trip(A1), trip(A2)]), F, B, E, src, average=False)
    Cp = wn.correlator(wn.Plan([ppop], [ppop]), F, B, E, src, average=False)
    Ch = wn.correlator(wn.Plan([hhop], [hhop]), F, B, E, src, average=False)
    dev_s = dev_t = dev_p = dev_h = 0.0
    G = fk.G
    for k, s in enumerate(src):
        for tau in range(Nt):
            t = (s + tau) % Nt
            Gf, Gb = G[t, :, s, :], G[s, :, t, :]
            if tau == 0:
                Gb = ppp_wick.backward_equal_time(G[s, :, s, :])
            for i, Ai in enumerate((A1, A2)):
                for j, Aj in enumerate((A1, A2)):
                    X, S = ppp_wick.exciton(Ai, Aj, Gf, Gb, G[t, :, t, :], G[s, :, s, :])
                    dev_s = max(dev_s, abs(Cs[i, j, k, tau] - S) / np.abs(Cs).max())
                    dev_t = max(dev_t, abs(Ct[i, j, k, tau] - X) / np.abs(Ct).max())
            dev_p = max(dev_p, abs(Cp[0, 0, k, tau] - ppp_wick.pp(Bs, Bs, Gf)) / np.abs(Cp).max())
            dev_h = max(dev_h, abs(Ch[0, 0, k, tau] - ppp_wick.hh(Bs, Bs, Gb)) / np.abs(Ch).max())
    results["c ppp_wick exciton singlet"] = dev_s
    results["c ppp_wick exciton triplet"] = dev_t
    results["c ppp_wick pp"] = dev_p
    results["c ppp_wick hh"] = dev_h


def check_d(results, rng):
    # d. charge conjugation on a bipartite chain: <C(X) C(Y)>[phi] = <X Y>[-phi]; C(C(O)) = +-O
    n, Nt = 4, 6
    K = lattice("chain", n)
    phi = rng.normal(0.0, 0.7, (Nt, n))
    s_sub = (-1.0) ** np.arange(n)
    lam, W = np.linalg.eigh(K)
    V = W                                                          # hopping orbitals: closed under the map
    P = wn.window_ph_matrix(V, s_sub)
    src = [0, 4]
    Gp = np.linalg.inv(ppp_ed.fermion_matrix(K, phi, 0.35, "particle")).reshape(Nt, n, Nt, n)
    Gm = np.linalg.inv(ppp_ed.fermion_matrix(K, -phi, 0.35, "particle")).reshape(Nt, n, Nt, n)
    Fp, Bp, Ep = wn.blocks_from_G(Gp, V, src)
    Fm, Bm, Em = wn.blocks_from_G(Gm, V, src)
    dev_c = dev_cc = 0.0
    for name, ops in operator_sets(n).items():
        cops = [wn.charge_conjugate(o, P) for o in ops]
        lhs = wn.correlator(wn.Plan(cops, cops), Fp, Bp, Ep, src, average=False)
        rhs = wn.correlator(wn.Plan(ops, ops), Fm, Bm, Em, src, average=False)
        dev_c = max(dev_c, rel(lhs, rhs))
        for o in ops:
            cc = wn.charge_conjugate(wn.charge_conjugate(o, P), P)
            a = dict((f, c) for c, f in o.terms)
            b = dict((f, c) for c, f in cc.terms)
            sgn = (-1) ** (len(o.terms[0][1]))
            dev_cc = max(dev_cc, max(abs(b.get(f, 0) - sgn * a.get(f, 0)) for f in set(a) | set(b)))
    results["d <C(X) C(Y)>[phi] = <X Y>[-phi]"] = dev_c
    results["d C(C(O)) = (-1)^(number of fields) O"] = dev_cc


def check_e(results, rng):
    # e. the disconnected part: with no propagation between different times (F, B = 0 at tau >= 1) the correlator of
    # neutral operators is its fully disconnected part, 1/n_src sum_s <O_i(s + tau)><O_j^+(s)> from one_point; the
    # shift to the all-slice estimate vanishes when every slice is a source
    n, Nt, m = 4, 6, 4
    fk = Fock(lattice("chain", n), rng.normal(0.0, 0.7, (Nt, n)), 0.35)
    V = random_window(n, m, rng)
    ops = operator_sets(m)["2-field exciton singlet"] + operator_sets(m)["4-field 1TT"]
    src = [0, 3]
    F, B, E = wn.blocks_from_G(fk.G, V, src)
    F[:, 1:], B[:, 1:] = 0, 0
    C = wn.correlator(wn.Plan(ops, ops), F, B, E, src)
    a, b = wn.one_point(ops, E)
    tt = (np.array(src)[None, :] + np.arange(Nt)[:, None]) % Nt
    D_src = np.einsum("iuk,jk->iju", a[:, tt], b[:, src]) / len(src)
    results["e factorized correlator (no propagation) = source estimate from one_point, tau >= 1"] = \
        rel(C[:, :, 1:], D_src[:, :, 1:])
    D_all = np.einsum("iut,jt->iju", a[:, (np.arange(Nt)[:, None] + np.arange(Nt)[None, :]) % Nt], b) / Nt
    results["e disconnected_shift = all-slice minus source estimate"] = \
        rel(wn.disconnected_shift(a, b, src), D_all - D_src)
    results["e disconnected_shift = 0 when every slice is a source"] = \
        float(np.max(np.abs(wn.disconnected_shift(a, b, list(range(Nt))))) / np.max(np.abs(D_all)))


def check_f(results, rng):
    # f. three-point functions <O_i(s + T) X(s + tau) O_j^+(s)> with one-body insertions X (complex, plus a constant),
    # all 0 < tau < T, sink times that wrap; sinks and sources of different operator lists (singlet excitons and 1TT,
    # triplet excitons, pp pairs); sources on every slice and on every second slice
    for kind, n, Nt, m, src, Ts in (("chain", 4, 6, 3, list(range(6)), [2, 3, 4, 5]),
                                    ("triangle", 4, 6, 4, [1, 3, 5], [2, 4])):
        phi = rng.normal(0.0, 0.7, (Nt, n)) + 1j * rng.normal(0.0, 0.2, (Nt, n))
        fk = Fock(lattice(kind, n), phi, 0.35)
        V = random_window(n, m, rng)
        F, B, E = wn.blocks_from_G(fk.G, V, src)
        xs = [rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)) for _ in range(2)]
        consts = [0.0, 0.8 - 0.3j]
        Xf = [fk.op(wn.Operator([(x[a, b], ((1, s, a), (0, s, b))) for a in range(m) for b in range(m) for s in (0, 1)]),
                    V) + c * fk.I for x, c in zip(xs, consts)]
        sets = operator_sets(m)
        cases = {"singlet excitons -> 1TT, excitons": (sets["4-field 1TT"] + sets["2-field exciton singlet"][:1],
                                                       sets["2-field exciton singlet"][:2]),
                 "triplet excitons M=1": (sets["2-field exciton triplet M=1"], sets["2-field exciton triplet M=1"]),
                 "pp singlets": (sets["2-field pp singlet"], sets["2-field pp singlet"])}
        for name, (sinks, sources_ops) in cases.items():
            C3 = wn.correlator3(wn.Plan(sinks, sources_ops), F, B, E, src, Ts, xs, consts, average=False)
            ref = np.zeros_like(C3)
            Ws = [fk.op(o.dagger(), V) for o in sinks]
            Ys = [fk.op(o, V) for o in sources_ops]
            for k, s in enumerate(src):
                for iT, T in enumerate(Ts):
                    for tau in range(1, T):
                        for i, Wi in enumerate(Ws):
                            for x, X in enumerate(Xf):
                                for j, Yj in enumerate(Ys):
                                    ref[i, x, j, k, iT, tau] = fk.corr3(Wi, X, Yj, s, tau, T)
            results[f"f {kind}{n} 3-point {name}"] = rel(C3, ref)
        # the identity as the sink: <X(s + tau) O_j^+(s)>, the vacuum term of a vacuum-channel sink
        ident = wn.Operator([(1.0, ())])
        sources_ops = sets["2-field exciton singlet"][:2]
        C2x = wn.correlator3(wn.Plan([ident], sources_ops), F, B, E, src, Ts, xs, consts, average=False)
        Ys = [fk.op(o, V) for o in sources_ops]
        ref = np.zeros_like(C2x)
        for k, s in enumerate(src):
            for iT, T in enumerate(Ts):
                for tau in range(1, T):
                    for x, X in enumerate(Xf):
                        for j, Yj in enumerate(Ys):
                            ref[0, x, j, k, iT, tau] = fk.corr(X, Yj, s, tau)
        results[f"f {kind}{n} identity sink: <X(s + tau) O^+(s)>"] = rel(C2x, ref)
        try:
            wn.correlator3(wn.Plan(sinks, sources_ops), F, B, E, src, [1], xs)
            results[f"f {kind}{n} sink off the source slices is refused"] = 0.0 if len(src) == Nt else 1.0
        except ValueError:
            results[f"f {kind}{n} sink off the source slices is refused"] = 0.0 if len(src) < Nt else 1.0


def check_g(results, rng):
    # g. dressed source operators: the exact traces with the operator dressed by the field of the source slice
    for kind, n, Nt, m in (("chain", 4, 6, 3), ("triangle", 4, 5, 4)):
        phi, delta = rng.normal(0.0, 0.7, (Nt, n)) + 1j * rng.normal(0.0, 0.2, (Nt, n)), 0.35
        fk = Fock(lattice(kind, n), phi, delta)
        V = random_window(n, m, rng)
        d = phi - phi.mean(axis=1, keepdims=True)
        src = list(range(Nt))
        F, B, E = wn.blocks_from_G(fk.G, V, src)
        Fd, Bd, D = wn.dressed_blocks_from_G(fk.G, V, src, phi)
        for name, ops in operator_sets(m).items():
            K = wn.correlator_dressed(wn.Plan(ops, ops), F, B, E, Fd, Bd, D, src, delta, average=False)
            ref = np.zeros_like(K)
            Xs = [fk.op(o.dagger(), V) for o in ops]
            for j, o in enumerate(ops):
                Y0 = fk.op(o, V)
                for k, s in enumerate(src):
                    Y = fk.commutator(Y0, d[s], delta)
                    for i, X in enumerate(Xs):
                        for tau in range(Nt):
                            ref[i, j, k, tau] = fk.corr(X, Y, s, tau)
            results[f"g {kind}{n} dressed sources: {name}"] = rel(K, ref)
        o = operator_sets(m)["3-field trion X+ (S=1/2)"][0]
        results[f"g {kind}{n} dressed operator = commutator with the density"] = \
            rel(fk.commutator(fk.op(o, V), d[1], delta), fk.op_dressed(o, V, d[1], delta))
        ops = operator_sets(m)["2-field exciton singlet"] + operator_sets(m)["4-field 1TT"]
        some = src[1::2]
        ref = np.array([[fk.corr(fk.I, fk.commutator(fk.op(o, V), d[s], delta), s, 0) for s in some] for o in ops])
        results[f"g {kind}{n} dressed one-point functions"] = \
            rel(wn.one_point_dressed(ops, E, Fd[some], Bd[some], some, delta), ref)


def write_propagators(group, G, V, phi, sources, T):
    """the particle datasets of the propagator program (eigenbasis) for one configuration, from the full M^-1: time
    sources `sources`, and allTimeSources up to T slices, with the dressed source vectors"""
    def put(g, name, x):
        d = g.create_dataset(name, data=np.asarray(x, complex).ravel())
        d.attrs["shape"] = np.array(np.shape(x))

    Nt, Vh = G.shape[0], np.conj(V).T
    d = phi - phi.mean(axis=1, keepdims=True)
    t = np.arange(Nt)
    pair = {(a, b): G[a, :, b, :] for a in t for b in t}
    put(group, "invM[t,t]", [Vh @ pair[a, a] @ V for a in t])
    for s in sources:
        put(group, f"invM[t,{s}]", [Vh @ pair[a, s] @ V for a in t])
        put(group, f"invM[{s},t]", [Vh @ pair[s, a] @ V for a in t])
        put(group, f"dressed/invM[t,{s}]", [Vh @ (pair[a, s] * d[s]) @ V for a in t])
        put(group, f"dressed/invM[{s},t]", [(Vh * d[s]) @ pair[s, a] @ V for a in t])
        put(group, f"dressed/d[{s}]", (Vh * d[s]) @ V)
    one = np.ones_like(d)
    for name, left, right, forward in (("invM[s+T,s]", one, one, True), ("invM[s,s+T]", one, one, False),
                                       ("dressed/invM[s+T,s]d[s]", one, d, True), ("dressed/d[s]invM[s,s+T]", d, one, False),
                                       ("dressed/d[s+T]invM[s+T,s]", d, one, True), ("dressed/invM[s,s+T]d[s+T]", one, d, False)):
        put(group, "allTimeSources/" + name, [[(Vh * left[a]) @ pair[a, b] @ (right[b][:, None] * V) for k in range(T + 1)
                                               for a, b in [((s + k) % Nt, s) if forward else (s, (s + k) % Nt)]] for s in t])
    put(group, "allTimeSources/dressed/d[s]", [(Vh * d[s]) @ V for s in t])


def check_h(results, rng):
    # h. every time slice as a source: pairs of times at most T slices apart
    import h5py
    import ppp_reduce_wick as rw
    n, m, delta = 4, 4, 0.35
    K = lattice("triangle", n)
    V = random_window(n, m, rng)
    ops = operator_sets(m)
    names = {"trion": "1+3-field hole and X+ (S=1/2, M=1/2)", "exciton": "2-field exciton singlet"}
    with tempfile.TemporaryDirectory() as tmp:
        wn.save_operator_set(os.path.join(tmp, "ops.h5"), {k: [(str(i), o, None) for i, o in enumerate(ops[v])]
                                                           for k, v in names.items()}, m, V)
        for Nt, T in ((8, 2), (6, 3), (5, 2)):            # a gap in between, none (even and odd Nt)
            src, every, near = [0, Nt // 2], np.arange(Nt), rw.all_times(Nt, T)
            middle = np.setdiff1d(every, near)
            tag, ref = f"h Nt = {Nt}, T = {T}", {k: 0.0 for k in names}
            refd, dev = {k: 0.0 for k in names}, np.zeros(3)
            # the other sources of the two configurations, and whether these were measured with dressed vectors too
            for h5, others, dressed in (("some.h5", (src, src), True), ("none.h5", ([], []), True),
                                        ("before.h5", (src, src), False), ("mixed.h5", (src, []), True)):
                with h5py.File(os.path.join(tmp, h5), "w") as f:
                    for c in range(2):
                        phi = np.random.default_rng(11 + c).normal(0.0, 0.7, (Nt, n)) + 0j
                        fk = Fock(K, phi, delta)
                        g = f.create_group(f"x/markovChain/{c}/propagator/eigenbasis/particle")
                        write_propagators(g, fk.G, V, phi, others[c], T)
                        if not dressed:
                            del g["dressed"]
                        if h5 != "some.h5":
                            continue
                        F, B, E = wn.blocks_from_G(fk.G, V, every)
                        X = wn.dressed_blocks_from_G(fk.G, V, every, phi)
                        dev[0] = max(dev[0], *(rel(a, b[:, near]) for a, b in zip(rw.all_time_blocks(g, Nt, T), (F, B))))
                        Y = rw.all_time_blocks(g, Nt, T, dressed=True)
                        dev[1] = max(dev[1], *(rel(a, b[:, near]) for a, b in zip(Y, X[:2])), rel(Y[2], X[2]))
                        for k, v in names.items():
                            plan = wn.Plan(ops[v], ops[v])
                            C = wn.correlator(plan, F, B, E, every, average=False)
                            dev[2] = max(dev[2], rel(wn.correlator(plan, F[:, near], B[:, near], E, every, average=False,
                                                                   taus=near), C[..., near]))
                            D = wn.correlator_dressed(plan, F, B, E, *X, every, delta, average=False)
                            for acc, x in ((ref, C), (refd, D)):
                                mean = x.mean(axis=2)
                                mean[..., middle] = x[:, :, src][..., middle].mean(axis=2)
                                acc[k] = acc[k] + mean / 2
                    f["x/Meta/propagator/eigenbasis/eigenvectors"] = V.ravel()
                    f["x/Meta/propagator/eigenbasis/eigenvectors"].attrs["shape"] = np.array(V.shape)
                with open(os.path.join(tmp, "run.yml"), "w") as f:
                    f.write(f"system: {{name: x, Nt: {Nt}, beta: {delta * Nt}, nions: {n}}}\nfileIO: {{h5file: {tmp}/{h5}}}\n")
                with contextlib.redirect_stdout(io.StringIO()):
                    rw.main([f"{tmp}/run.yml", "--ops", f"{tmp}/ops.h5", "--all-time-sources", "--dressed", "--bin", "2",
                             "--overwrite", "-o", f"{tmp}/out.h5"])
                with h5py.File(os.path.join(tmp, "out.h5")) as f:
                    for node, r in (("correlator", ref), ("correlator_dressed", refd)):
                        between = all(others) and (dressed or node == "correlator")
                        use = every if between else near
                        x = {k: np.moveaxis(f[f"sectors/{k}/{node}"][0], 0, 2) for k in names}
                        results[f"{tag} reduction, {h5[:-3]}, {node}, {'2 sources' if between else 'none'} in between"] = \
                            max(rel(x[k][..., use], r[k][..., use]) for k in names)
                        if not between and len(middle):
                            results[f"{tag} reduction, {h5[:-3]}, {node}: nan in between"] = \
                                float(not all(np.isnan(x[k][..., middle]).all() for k in names))
            for name, x in zip(("blocks", "dressed blocks", "correlators at some tau"), dev):
                results[f"{tag} {name}"] = x


def main(argv=None):
    sections = "".join(sys.argv[1:] if argv is None else argv) or "abcdefgh"
    results, rng = {}, np.random.default_rng(7)
    for x in sections:
        globals()[f"check_{x}"](results, rng)
    width = max(len(k) for k in results)
    bad = 0
    for k, v in results.items():
        ok = v < TOL
        bad += not ok
        print(f"{k:{width}s}  {v:.2e}  {'ok' if ok else 'FAIL'}")
    print(f"{len(results) - bad} of {len(results)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

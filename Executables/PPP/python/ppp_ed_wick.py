#!/usr/bin/env python3
r"""Exact multi-fermion correlators and low-lying spectra of the PPP model: the benchmark of ppp_reduce_wick.py.

    python ppp_ed_wick.py RUN.yml --ops OPS.h5 -o ED.h5 [--tol 1e-8] [--symmetry SYM.h5] [--spectrum 60]
    python ppp_ed_wick.py --self-test

Model and lattice correlators as in ppp_ed.py (energies in units of the hopping):

    H = -sum_{xy,s} K_xy c^+_{xs} c_{ys} + 1/2 sum_xy V_xy q_x q_y ,   W = exp(delta K^) exp(-delta H_V)

    C_ij(tau) = Tr[ W^(Nt - tau) O_i W^tau O_j^+ ] / Tr[ W^Nt ]        (cyclic trace, tau = 0 .. Nt-1)

for the operators of an operator set (ppp_wickn.save_operator_set; O_j^+ is the stored source form, O_i its
adjoint). Integrating out NSL's auxiliary field slice by slice is exact, so the HMC averages of ppp_reduce_wick.py
equal these up to statistics: no Trotter difference (ppp_ed.py; ppp_wickn writes the same operator ordering at
tau = 0 and the same antiperiodic sign). The one-point functions <O_i>, <O_i^+> are those of the sectors with the
quantum numbers of the vacuum.

Method (as ppp_ed.py's lowlying backend, with sparse one-spin operators, so up to about 14 sites): the leading
eigenpairs of the symmetrized transfer matrix S = D^1/2 E D^1/2 (E = e^{delta K} on both spins, D = e^{-delta H_V}) of
every (N_up, N_dn) sector; a sector or an eigenstate is dropped only when (lambda/lambda_0)^(Nt/2) < tol. For
tau <= Nt/2 the trace is expanded in eigenstates of the sector of W^(Nt - tau), otherwise (cyclically) of W^tau, and
the other factor is applied exactly.

Spectrum (--spectrum n): the n lowest states of the sector of the ground state, and of every sector the operator sets
reach from it (spectrum/<kind>/sector_<N_up>_<N_dn>, e.g. N - 1 for holes and X+, energies from the ground state), from the lattice transfer matrix
(E = -log(lambda/lambda_0)/delta, what fits of HMC correlators at this delta converge to) and from H (continuum),
with S(S+1) = |S_+ psi|^2 + S_z (S_z + 1), clusters of degenerate states, and, with --symmetry (a ppp_tube.py symmetry
file), the eigenvalues of the site permutations translation_a1, translation_a2 and C2prime within each cluster
(Fock-space permutation with fermion signs; the C2' parity relative to the ground state). Overlaps: for every
operator of the sectors that keep the particle numbers, src[n, j] = <n|O_j^+|0> and snk[n, i] = <0|O_i|n> over the
states n of the spectrum of the sector they reach: C_ij(tau) ~ sum_n snk[n, i] src[n, j] e^{-E_n tau} at low
temperature.

Output (h5): attrs stage = "ed_wick", Nt, beta, delta, Nx, tol, Z, ll0, ground_sector;
  sectors/<name>/labels, correlator (Nt, n, n) complex, expectation (2, n) complex (vacuum quantum numbers only)
  spectrum/<lattice|continuum>/energy, S2, cluster, a1, a2, C2 (angles of the permutation eigenvalues in degrees and
  C2' parities per state, nan without --symmetry); overlap/<lattice|continuum>/<name>/src, snk
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_ed  # noqa: E402
import ppp_wickn as wn  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# one spin species
# ---------------------------------------------------------------------------------------------------------------------

class Species:
    """states c^+_{i1} ... c^+_{ik}|0> (i1 < ... < ik) as bit patterns, by particle number; sparse operators"""

    def __init__(self, n):
        self.n = n
        allst = np.arange(2 ** n, dtype=np.int64)
        self.pop = np.array([bin(s).count("1") for s in range(2 ** n)], np.int64)
        self.states = {k: allst[self.pop == k] for k in range(n + 1)}
        self.occ = {k: ((self.states[k][:, None] >> np.arange(n)) & 1).astype(float) for k in range(n + 1)}
        self._ann = {}

    def dim(self, k):
        return len(self.states[k]) if 0 <= k <= self.n else 0

    def ann(self, x, k):
        """c_x from k to k - 1 particles, sparse (dim k-1, dim k)"""
        key = (x, k)
        if key not in self._ann:
            st = self.states[k]
            cols = np.nonzero((st >> x) & 1)[0]
            src = st[cols]
            rows = np.searchsorted(self.states[k - 1], src ^ (1 << x))
            sign = 1.0 - 2.0 * (self.pop[src & ((1 << x) - 1)] % 2)
            self._ann[key] = sp.csr_matrix((sign, (rows, cols)), shape=(self.dim(k - 1), self.dim(k)))
        return self._ann[key]

    def one_body(self, A, k):
        """sum_xy A_xy c^+_x c_y in the k-particle space, sparse"""
        d = self.dim(k)
        M = sp.csr_matrix((d, d), dtype=np.result_type(A, float))
        if k == 0:
            return M
        for x, y in zip(*np.nonzero(A)):
            M = M + A[x, y] * (self.ann(x, k).T @ self.ann(y, k))
        return M.tocsr()

    def permutation(self, perm, k):
        """site permutation U c^+_x U^-1 = c^+_{perm[x]}: (target index, sign) per state of k particles"""
        st = self.states[k]
        tgt, sign = np.empty(len(st), np.int64), np.empty(len(st))
        for i, s in enumerate(st):
            img = [int(perm[x]) for x in range(self.n) if (s >> x) & 1]
            inv = sum(1 for p in range(len(img)) for q in range(p + 1, len(img)) if img[p] > img[q])
            tgt[i] = sum(1 << y for y in img)
            sign[i] = -1.0 if inv % 2 else 1.0
        return np.searchsorted(st, tgt), sign


def _left(M, v):
    """M @ v on the first (spin up) index of v (B, da, db)"""
    B, da, db = v.shape
    out = M @ v.transpose(1, 0, 2).reshape(da, B * db)
    return np.asarray(out).reshape(M.shape[0], B, db).transpose(1, 0, 2)


def _right(M, v):
    """v @ M^T on the second (spin down) index of v (B, da, db)"""
    B, da, db = v.shape
    out = M @ v.reshape(B * da, db).T
    return np.asarray(out).T.reshape(B, da, M.shape[0])


# ---------------------------------------------------------------------------------------------------------------------
# the model in (N_up, N_dn) sectors
# ---------------------------------------------------------------------------------------------------------------------

class Model:
    def __init__(self, K, V, beta, Nt):
        self.K, self.V = np.asarray(K, float), np.asarray(V, float)
        self.n = len(self.K)
        self.beta, self.Nt = float(beta), int(Nt)
        self.delta = self.beta / self.Nt
        self.sp = Species(self.n)
        self.kvals = np.linalg.eigvalsh(self.K)
        self._K, self._E = {}, {}

    def sectors(self):
        return [(a, b) for a in range(self.n + 1) for b in range(self.n + 1)]

    def valid(self, s):
        return 0 <= s[0] <= self.n and 0 <= s[1] <= self.n

    def Kk(self, k):
        if k not in self._K:
            self._K[k] = self.sp.one_body(self.K, k)
        return self._K[k]

    def Ek(self, k):
        if k not in self._E:
            self._E[k] = sla.expm(self.delta * self.Kk(k).toarray())
        return self._E[k]

    def HV(self, a, b):
        """diagonal of H_V, (dim_a, dim_b): q = n_up + n_dn - 1 = (n_up - 1/2) + (n_dn - 1/2)"""
        A, B = self.sp.occ[a] - 0.5, self.sp.occ[b] - 0.5
        al = np.einsum("ix,xy,iy->i", A, self.V, A)
        be = np.einsum("jx,xy,jy->j", B, self.V, B)
        return 0.5 * (al[:, None] + be[None, :] + 2.0 * (A @ self.V @ B.T))

    def log_lambda_bound(self, a, b):
        kmax = self.kvals[::-1]
        return self.delta * (kmax[:a].sum() + kmax[:b].sum() - self.HV(a, b).min())

    def apply_W(self, s, v, Dv):
        """W v = (E_a x E_b)(D v) for v (B, da, db)"""
        return np.matmul(np.matmul(self.Ek(s[0]), Dv * v), self.Ek(s[1]).T)

    def lattice_eigs(self, s, nev):
        """largest nev eigenpairs of S = D^1/2 (E_a x E_b) D^1/2 in sector s"""
        a, b = s
        da, db = self.sp.dim(a), self.sp.dim(b)
        Dh = np.exp(-0.5 * self.delta * self.HV(a, b))
        Ea, Eb = self.Ek(a), self.Ek(b)
        d = da * db
        if d <= max(1500, 2 * nev + 1):
            S = Dh.ravel()[:, None] * np.kron(Ea, Eb) * Dh.ravel()[None, :]
            lam, Q = np.linalg.eigh(0.5 * (S + S.T))
            lam, Q = lam[::-1][:nev], Q[:, ::-1][:, :nev]
        else:
            op = spla.LinearOperator((d, d), dtype=float,
                                     matvec=lambda v: (Dh * (Ea @ (Dh * v.reshape(da, db)) @ Eb.T)).ravel())
            lam, Q = spla.eigsh(op, k=min(nev, d - 2), which="LA", tol=1e-12, ncv=min(d - 1, max(2 * nev + 1, 40)))
            o = np.argsort(lam)[::-1]
            lam, Q = lam[o], Q[:, o]
        if lam.min() <= 0:
            raise RuntimeError("transfer matrix is not positive")
        return dict(loglam=np.log(lam), Q=Q, Dh=Dh, full=(len(lam) == d))

    def continuum_eigs(self, s, nev):
        """lowest nev eigenpairs of H in sector s"""
        a, b = s
        da, db = self.sp.dim(a), self.sp.dim(b)
        hv = self.HV(a, b)
        Ka, Kb = self.Kk(a), self.Kk(b)
        d = da * db
        if d <= 1500:
            H = -(np.kron(Ka.toarray(), np.eye(db)) + np.kron(np.eye(da), Kb.toarray()))
            H[np.diag_indices_from(H)] += hv.ravel()
            E, Q = np.linalg.eigh(H)
            return E[:nev], Q[:, :nev]

        def mv(v):
            v = v.reshape(da, db)
            return (-(Ka @ v) - (Kb @ v.T).T + hv * v).ravel()

        op = spla.LinearOperator((d, d), dtype=float, matvec=mv)
        E, Q = spla.eigsh(op, k=min(nev, d - 2), which="SA", tol=1e-12, ncv=min(d - 1, max(2 * nev + 1, 40)))
        o = np.argsort(E)
        return E[o], Q[:, o]


# ---------------------------------------------------------------------------------------------------------------------
# operators of a window on Fock vectors
# ---------------------------------------------------------------------------------------------------------------------

class Window:
    """fields of window orbitals: c^+_a = sum_x Vw[x, a] c^+_x, c_a = sum_x conj(Vw[x, a]) c_x"""

    def __init__(self, model, Vw):
        self.m, self.Vw = model, np.asarray(Vw)
        self._c = {}

    def field(self, dag, alpha, k):
        """creator into k particles (dim k, dim k-1) or annihilator from k particles (dim k-1, dim k)"""
        key = (dag, alpha, k)
        if key not in self._c:
            sp_ = self.m.sp
            if dag:
                M = sum(self.Vw[x, alpha] * sp_.ann(x, k).T for x in range(sp_.n) if self.Vw[x, alpha] != 0)
            else:
                M = sum(np.conj(self.Vw[x, alpha]) * sp_.ann(x, k) for x in range(sp_.n) if self.Vw[x, alpha] != 0)
            self._c[key] = sp.csr_matrix(M)
        return self._c[key]

    @staticmethod
    def shift(op):
        sh = {tuple(np.sum([[(1 if d else -1) * (s == 0), (1 if d else -1) * (s == 1)] for d, s, _ in f], axis=0))
              for _, f in op.terms}
        if len(sh) != 1:
            raise ValueError("terms of an operator change the particle numbers differently")
        return tuple(int(x) for x in sh.pop())

    def apply(self, op, v, s):
        """op v for v (B, da, db) in sector s; fields act right to left; spin-down fields carry (-1)^(N_up)"""
        n = self.m.n
        out = None
        for coef, fields in op.terms:
            w, a, b = v, s[0], s[1]
            for d, spin, alpha in reversed(fields):
                if spin == 0:
                    k = a + 1 if d else a
                    if not 0 < k <= n:
                        w = None
                        break
                    w = _left(self.field(d, alpha, k), w)
                    a += 1 if d else -1
                else:
                    k = b + 1 if d else b
                    if not 0 < k <= n:
                        w = None
                        break
                    w = (-1.0 if a % 2 else 1.0) * _right(self.field(d, alpha, k), w)
                    b += 1 if d else -1
            if w is None:
                continue
            out = coef * w if out is None else out + coef * w
        return out


# ---------------------------------------------------------------------------------------------------------------------
# ED: dominant states, correlators, spectrum
# ---------------------------------------------------------------------------------------------------------------------

def dominant_states(model, tol, nev0=16, verbose=True):
    """eigenpairs of every sector that can contribute more than tol (ppp_ed.propagators_lowlying, steps 1-2)"""
    Nt = model.Nt
    cut = math.log(tol) / (Nt // 2)
    t0 = time.time()
    bounds = {s: model.log_lambda_bound(*s) for s in model.sectors()}
    lead, ll0 = {}, -np.inf
    for s in sorted(model.sectors(), key=lambda s: -bounds[s]):
        if bounds[s] < ll0 + cut:
            continue
        lead[s] = model.lattice_eigs(s, 1)["loglam"][0]
        ll0 = max(ll0, lead[s])
    keep = [s for s in lead if lead[s] >= ll0 + cut]
    sec = {}
    for s in keep:
        nev = nev0
        while True:
            d = model.lattice_eigs(s, nev)
            if d["full"] or d["loglam"][-1] < ll0 + cut:
                break
            nev *= 2
        m = d["loglam"] >= ll0 + cut
        sec[s] = dict(loglam=d["loglam"][m], Q=d["Q"][:, m], Dh=d["Dh"])
        if verbose:
            print(f"#   sector {s}: dim {d['Q'].shape[0]}, {m.sum()} states kept, "
                  f"E_min = {-(d['loglam'][0] - ll0) / model.delta:.6f}", flush=True)
    Z = sum(np.exp(Nt * (d["loglam"] - ll0)).sum() for d in sec.values())
    if verbose:
        print(f"# {len(sec)} of {len(bounds)} sectors contribute (tol {tol:g}); {time.time() - t0:.1f} s", flush=True)
    return sec, ll0, Z


def _states(model, d, s, ks):
    da, db = model.sp.dim(s[0]), model.sp.dim(s[1])
    Q = d["Q"][:, ks].T.reshape(-1, da, db)
    return d["Dh"] * Q, Q / d["Dh"]                                  # left, right eigenvectors of W


def _fill(vs):
    """None (an operator all of whose terms leave the valid particle numbers on the way, e.g. a trion next to a single
    hole near an empty sector) as zero vectors of the shape of the others; None if all are"""
    ref = next((v for v in vs if v is not None), None)
    return None if ref is None else [np.zeros_like(ref) if v is None else v for v in vs]


def correlators(model, win, ops, sec, ll0, Z, chunk=8):
    """C[tau, i, j] = Tr[W^(Nt-tau) O_i W^tau O_j^+]/Z for the source-form operators ops"""
    Nt, half = model.Nt, model.Nt // 2
    Y = ops
    X = [o.dagger() for o in ops]
    shift = Window.shift(Y[0])
    if any(Window.shift(o) != shift for o in Y):
        raise ValueError("operators of one sector must change the particle numbers alike")
    n = len(ops)
    C = np.zeros((Nt, n, n), complex)
    vdot = lambda A, B: np.einsum("kab,kab->k", np.conj(A), B)      # noqa: E731
    for s in model.sectors():
        s2 = (s[0] + shift[0], s[1] + shift[1])
        if not model.valid(s2) or (s not in sec and s2 not in sec):
            continue
        Dv_s = np.exp(-model.delta * model.HV(*s))
        Dv_2 = np.exp(-model.delta * model.HV(*s2))
        if s in sec:                                 # tau <= Nt/2: Tr_s[W_s^(Nt-tau) X W_s2^tau Y]
            d = sec[s]
            for ks in [slice(i, i + chunk) for i in range(0, len(d["loglam"]), chunk)]:
                left, right = _states(model, d, s, ks)
                R = _fill([win.apply(y, right, s) for y in Y])        # in s2
                L = _fill([win.apply(y, left, s) for y in Y])         # <left|X_i w> = <Y_i left|w>
                if R is None:
                    continue
                for tau in range(half + 1):
                    w = np.exp((Nt - tau) * (d["loglam"][ks] - ll0))
                    for i in range(n):
                        for j in range(n):
                            C[tau, i, j] += np.sum(w * vdot(L[i], R[j]))
                    if tau < half:
                        R = [model.apply_W(s2, r, Dv_2) * math.exp(-ll0) for r in R]
        if s2 in sec:                                # tau > Nt/2: Tr_s2[W_s2^tau Y W_s^(Nt-tau) X]
            d = sec[s2]
            for ks in [slice(i, i + chunk) for i in range(0, len(d["loglam"]), chunk)]:
                left, right = _states(model, d, s2, ks)
                R = _fill([win.apply(x, right, s2) for x in X])       # in s
                L = _fill([win.apply(x, left, s2) for x in X])        # <left|Y_j w> = <X_j left|w>
                if R is None:
                    continue
                for m_ in range(1, Nt - half):
                    R = [model.apply_W(s, r, Dv_s) * math.exp(-ll0) for r in R]
                    tau = Nt - m_
                    w = np.exp(tau * (d["loglam"][ks] - ll0))
                    for i in range(n):
                        for j in range(n):
                            C[tau, i, j] += np.sum(w * vdot(L[j], R[i]))
    return C / Z


def expectations(model, win, ops, sec, ll0, Z):
    """(<O_i>, <O_i^+>) for operators that keep the particle numbers; None otherwise"""
    if Window.shift(ops[0]) != (0, 0):
        return None
    out = np.zeros((2, len(ops)), complex)
    for s, d in sec.items():
        left, right = _states(model, d, s, slice(None))
        w = np.exp(model.Nt * (d["loglam"] - ll0))
        for i, o in enumerate(ops):
            for row, op in enumerate((o.dagger(), o)):
                r = win.apply(op, right, s)
                if r is not None:
                    out[row, i] += np.sum(w * np.einsum("kab,kab->k", np.conj(left), r))
    return out / Z


def spin_s2(model, Q, s):
    """S(S+1) = |S_+ psi|^2 + S_z (S_z + 1) (S^2 = S_- S_+ + S_z (S_z + 1)) for the states psi (columns of Q, normalized)
    of sector s = (a, b), S_z = (a - b)/2"""
    a, b = s
    sz = 0.5 * (a - b)
    if a + 1 > model.n or b < 1:                                         # S_+ psi = 0
        return np.full(Q.shape[1], sz * (sz + 1))
    sp_ = model.sp
    v = Q.T.reshape(-1, sp_.dim(a), sp_.dim(b))
    out = None
    for x in range(model.n):
        w = (-1.0 if a % 2 else 1.0) * _right(sp_.ann(x, b), v)        # c_{x dn}
        w = _left(sp_.ann(x, a + 1).T, w)                                # c^+_{x up}
        out = w if out is None else out + w
    return np.einsum("kab,kab->k", np.conj(out), out).real + sz * (sz + 1)


def apply_perm(model, s, v, cache, perm, name):
    key = (name, s)
    if key not in cache:
        cache[key] = (model.sp.permutation(perm, s[0]), model.sp.permutation(perm, s[1]))
    (ta, sa), (tb, sb) = cache[key]
    out = np.zeros_like(v)
    out[:, ta[:, None], tb[None, :]] = (sa[:, None] * sb[None, :]) * v
    return out


def labels(model, s, E, Q, perms, ground_c2=None, tol=1e-7):
    """per state: S(S+1), cluster index, permutation eigenvalue angles (a1, a2) and C2' parity within clusters
    (relative to ground_c2, the raw parity of the ground state; None: of this sector's lowest state), and ground_c2"""
    S2 = spin_s2(model, Q, s)
    nst = len(E)
    cl = np.zeros(nst, int)
    for k in range(1, nst):
        cl[k] = cl[k - 1] + (abs(E[k] - E[k - 1]) > tol * max(1.0, abs(E[k])))
    a1, a2, c2 = np.full(nst, np.nan), np.full(nst, np.nan), np.full(nst, np.nan)
    if perms:
        da, db = model.sp.dim(s[0]), model.sp.dim(s[1])
        v = Q.T.reshape(-1, da, db)
        cache = {}
        for c in range(cl.max() + 1):
            idx = np.nonzero(cl == c)[0]
            vc = v[idx]
            reps = {}
            for g, P in perms.items():
                Pv = apply_perm(model, s, vc, cache, P, g)
                reps[g] = np.einsum("kab,lab->kl", np.conj(vc), Pv)
            # simultaneous eigenbasis: diagonalize a generic combination of the translations, then C2' parity of
            # q = 0 states; the momenta come from the commuting translations
            T = reps["a1"] + 0.37 * reps["a2"]
            w, U = np.linalg.eig(T)
            for k_, u in enumerate(U.T):
                u = u / np.linalg.norm(u)
                e1 = np.vdot(u, reps["a1"] @ u)
                e2 = np.vdot(u, reps["a2"] @ u)
                a1[idx[k_]] = np.degrees(np.angle(e1))
                a2[idx[k_]] = np.degrees(np.angle(e2))
            # C2' commutes with the translations only at q = 0 (it maps q -> -q): parity within the q = 0 subspace
            q0 = [k_ for k_ in range(len(idx)) if abs(a1[idx[k_]]) < 1e-6 and abs(a2[idx[k_]]) < 1e-6]
            if q0:
                B = U[:, q0]
                B, _ = np.linalg.qr(B)
                Cr = B.conj().T @ reps["C2'"] @ B
                pw = np.linalg.eigvals(Cr).real
                for k_, p in zip(q0, sorted(pw, reverse=True)):
                    c2[idx[k_]] = np.round(p)
            if len(idx) == 2 and not q0:                  # a +-q pair: C2' swaps the two momenta
                c2[idx] = np.nan
        if ground_c2 is None:
            ground_c2 = c2[0]
        c2 = c2 * ground_c2
    return S2, cl, a1, a2, c2, ground_c2


def spectrum(model, s, nev, continuum, perms, ground_c2=None, ref=None):
    """the nev lowest states of sector s: energies relative to ref (the "ref" of the ground sector's spectrum, so that
    the states of other sectors, e.g. N -/+ 1, are measured from the ground state; None: this sector's lowest)"""
    if continuum:
        E, Q = model.continuum_eigs(s, nev)
        r = E[0] if ref is None else ref
        E = E - r
        left = right = Q
    else:
        d = model.lattice_eigs(s, nev)
        r = d["loglam"][0] if ref is None else ref
        E = -(d["loglam"] - r) / model.delta
        Q = d["Q"]
        left, right = d["Dh"].ravel()[:, None] * Q, Q / d["Dh"].ravel()[:, None]
    S2, cl, a1, a2, c2, g2 = labels(model, s, E, Q, perms, ground_c2)
    return dict(energy=E, S2=S2, cluster=cl, a1=a1, a2=a2, C2=c2, left=left, right=right, Q=Q, ref=r, ground_c2=g2)


def overlaps(model, win, ops, s0, spec0, s, spec):
    """src[n, j] = <n|O_j^+|0>, snk[n, i] = <0|O_i|n>: |0> the ground state (sector s0, spectrum spec0), n the states of
    spec (sector s); None unless the operators take s0 to s"""
    if tuple(np.add(s0, Window.shift(ops[0]))) != tuple(s):
        return None
    d0 = (model.sp.dim(s0[0]), model.sp.dim(s0[1]))
    L0 = spec0["left"][:, :1].T.reshape(1, *d0)
    R0 = spec0["right"][:, :1].T.reshape(1, *d0)
    da, db = model.sp.dim(s[0]), model.sp.dim(s[1])
    L = spec["left"].T.reshape(-1, da, db)
    R = spec["right"].T.reshape(-1, da, db)
    src = np.zeros((len(L), len(ops)), complex)
    snk = np.zeros((len(L), len(ops)), complex)
    for j, o in enumerate(ops):
        y0 = win.apply(o, R0, s0)[0]                     # O_j^+ |0>
        src[:, j] = np.einsum("kab,ab->k", np.conj(L), y0)
        x0 = win.apply(o, L0, s0)[0]                     # <0| O_j = (O_j^+ <0|^+)^+
        snk[:, j] = np.einsum("ab,kab->k", np.conj(x0), R)
    return dict(src=src, snk=snk)


# ---------------------------------------------------------------------------------------------------------------------
# input, output, self-test
# ---------------------------------------------------------------------------------------------------------------------

def load_model(yml_path):
    import yaml
    with open(yml_path) as f:
        y = yaml.safe_load(f)
    K = ppp_ed.hopping_matrix(y["system"])
    V = ppp_ed.interaction_matrix(y)
    if float(y["system"].get("mu", 0)) != 0 or float(y["system"].get("offset", 0)) != 0:
        raise SystemExit("ppp_ed_wick.py: mu = 0 and offset = 0 only")
    return Model(K, V, float(y["system"]["beta"]), int(y["system"]["Nt"])), y


def load_perms(path):
    import h5py
    with h5py.File(path, "r") as f:
        return {"a1": f["translation_a1"][()], "a2": f["translation_a2"][()], "C2'": f["C2prime"][()]}


def run(args):
    import h5py
    model, y = load_model(args.yml)
    opsets, m, Vw = wn.load_operator_set(args.ops)
    if Vw is None:
        raise SystemExit("the operator set has no window/eigenvectors")
    win = Window(model, Vw)
    print(f"# {args.yml}: {model.n} sites, beta = {model.beta:g}, Nt = {model.Nt}; window of {m} orbitals", flush=True)
    sec, ll0, Z = dominant_states(model, args.tol)
    s0 = max(sec, key=lambda s: sec[s]["loglam"][0])
    perms = load_perms(args.symmetry) if args.symmetry else None
    with h5py.File(args.output, "w") as f:
        a = f.attrs
        a["stage"], a["Nt"], a["beta"], a["delta"], a["Nx"] = "ed_wick", model.Nt, model.beta, model.delta, model.n
        a["tol"], a["Z"], a["ll0"], a["ground_sector"] = args.tol, Z, ll0, np.array(s0)
        a["yml"], a["ops"] = os.path.abspath(args.yml), os.path.abspath(args.ops)
        for name, (labs, ops, _) in opsets.items():
            t0 = time.time()
            g = f.create_group(f"sectors/{name}")
            g["labels"] = np.array(labs, dtype=h5py.string_dtype())
            g["correlator"] = correlators(model, win, ops, sec, ll0, Z)
            ex = expectations(model, win, ops, sec, ll0, Z)
            if ex is not None:
                g["expectation"] = ex
            print(f"# {name}: {len(ops)} operators, {time.time() - t0:.1f} s", flush=True)
        if args.spectrum:
            # the ground sector, then every sector the operator sets reach from it (charged, S_z != 0), with the
            # energies measured from the ground state
            reach = []
            for _, ops, _ in opsets.values():
                s = tuple(int(x) for x in np.add(s0, Window.shift(ops[0])))
                if s != tuple(s0) and s not in reach and model.valid(s):
                    reach.append(s)
            for kind in ("continuum", "lattice"):
                spec0 = spectrum(model, s0, args.spectrum, kind == "continuum", perms)
                ground_c2 = spec0["ground_c2"]
                for s in [tuple(s0)] + reach:
                    spec = spec0 if s == tuple(s0) else spectrum(model, s, args.spectrum, kind == "continuum", perms,
                                                                 ground_c2, spec0["ref"])
                    node = f"spectrum/{kind}" + ("" if s == tuple(s0) else f"/sector_{s[0]}_{s[1]}")
                    g = f.require_group(node)
                    g.attrs["sector"] = np.array(s)
                    for k in ("energy", "S2", "cluster", "a1", "a2", "C2"):
                        g[k] = spec[k]
                    for name, (labs, ops, _) in opsets.items():
                        ov = overlaps(model, win, ops, s0, spec0, s, spec)
                        if ov is not None:
                            h = f.create_group(f"overlap/{kind}/{name}")
                            h.attrs["sector"] = np.array(s)
                            h["src"], h["snk"] = ov["src"], ov["snk"]
                    print(f"# spectrum ({kind}, sector {s}): " + ", ".join(
                        f"{e:.4f}[S2={s2:.2f},a1={a:.0f},C2={c:+.0f}]" for e, s2, a, c in
                        zip(spec["energy"][:12], spec["S2"][:12], spec["a1"][:12], spec["C2"][:12])), flush=True)
    print(f"wrote {args.output}")


def self_test():
    """4-site lattices: correlators of every operator kind against brute-force traces of the full Fock-space
    transfer matrix; the one-body propagator against ppp_ed.propagators_dense"""
    rng = np.random.default_rng(3)
    ok = True
    for kind in ("ring", "triangle"):
        n, Nt, beta = 4, 6, 1.7
        K = np.zeros((n, n))
        for i in range(n - 1):
            K[i, i + 1] = K[i + 1, i] = 1.0
        if kind == "ring":
            K[0, 3] = K[3, 0] = 1.0
        else:
            K[0, 2] = K[2, 0] = 0.7
        A = rng.normal(size=(n, n))
        V = A @ A.T / n + 1.5 * np.eye(n)
        model = Model(K, V, beta, Nt)
        Vw = np.linalg.qr(rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)))[0]
        win = Window(model, Vw)
        # brute force: full Fock space, modes (x, up) = x, (x, dn) = n + x (as test_ppp_wickn.Fock)
        mm, dim = 2 * n, 2 ** (2 * n)
        smat, Z2, I2 = np.array([[0, 1], [0, 0]]), np.diag([1, -1]), np.eye(2)

        def ann(j):
            out = np.eye(1)
            for o in [Z2] * j + [smat] + [I2] * (mm - j - 1):
                out = np.kron(out, o)
            return out

        c = [ann(j) for j in range(mm)]
        cd = [x.T for x in c]
        Kh = sum(K[x, y] * (cd[x] @ c[y] + cd[n + x] @ c[n + y]) for x in range(n) for y in range(n) if K[x, y])
        q = [cd[x] @ c[x] + cd[n + x] @ c[n + x] - np.eye(dim) for x in range(n)]
        HV = 0.5 * sum(V[x, y] * q[x] @ q[y] for x in range(n) for y in range(n))
        W = sla.expm(model.delta * Kh) @ sla.expm(-model.delta * HV)
        Wp = [np.linalg.matrix_power(W, t) for t in range(Nt + 1)]
        Zb = np.trace(Wp[Nt])

        def fock(op):
            out = np.zeros((dim, dim), complex)
            for coef, fields in op.terms:
                mat = coef * np.eye(dim)
                for d, s, al in fields:
                    f = (sum(Vw[x, al] * cd[x + n * s] for x in range(n)) if d else
                         sum(np.conj(Vw[x, al]) * c[x + n * s] for x in range(n)))
                    mat = mat @ f
                out = out + mat
            return out

        h = wn.HALF
        sets = {"particle": [wn.creator_spinor(a)[h] for a in range(3)],
                "hole": [wn.annihilator_spinor(a)[h] for a in range(3)],
                "X_S0": [wn.exciton(cc, v, 0)[0] for cc in range(3) for v in range(3)],
                "X_S1": [wn.exciton(cc, v, 1)[0] for cc in range(3) for v in range(3)],
                "X_S1_M1": [wn.exciton(cc, v, 1)[1] for cc in range(3) for v in range(2)],
                "pp": [wn.pair(0, 1, 0)[0], wn.pair(1, 2, 0)[0]],
                "trion": [wn.trion(0, 1, 2, wn.HALF)[wn.HALF], wn.trion(1, 0, 2, wn.HALF)[wn.HALF]],
                "h+trion": [wn.annihilator_spinor(2)[wn.HALF], wn.trion(0, 1, 2, wn.HALF)[wn.HALF]],
                "TT": [wn.triplet_pair(0, 1, 2, 0, 0)[0]]}
        sec, ll0, Z = dominant_states(model, 1e-14, verbose=False)
        for name, ops in sets.items():
            C = correlators(model, win, ops, sec, ll0, Z)
            ref = np.zeros_like(C)
            for i, oi in enumerate(ops):
                Xi = fock(oi.dagger())
                for j, oj in enumerate(ops):
                    Yj = fock(oj)
                    for t in range(Nt):
                        ref[t, i, j] = np.trace(Wp[Nt - t] @ Xi @ Wp[t] @ Yj) / Zb
            scale = np.max(np.abs(ref))
            err = np.max(np.abs(C - ref)) / scale
            ex = expectations(model, win, ops, sec, ll0, Z)
            if ex is not None:                       # <O> vanishes for S = 1: deviation in units of the correlator
                exr = np.array([[np.trace(Wp[Nt] @ fock(o.dagger())) / Zb for o in ops],
                                [np.trace(Wp[Nt] @ fock(o)) / Zb for o in ops]])
                err = max(err, np.max(np.abs(ex - exr)) / scale)
            good = err < 1e-10
            ok &= good
            print(f"{kind:8s} {name:8s} max rel deviation {err:.1e} {'ok' if good else 'FAIL'}")
        # one-body against ppp_ed (no window: unit vectors)
        G = ppp_ed.propagators_dense(ppp_ed.PPP(K, V, beta, Nt))["particle"]
        win1 = Window(model, np.eye(n))
        C1 = correlators(model, win1, [wn.create(x, 0) for x in range(n)], sec, ll0, Z)
        err = np.max(np.abs(C1.real - G)) / np.max(np.abs(G))
        good = err < 1e-10
        ok &= good
        print(f"{kind:8s} G_p vs ppp_ed.propagators_dense: {err:.1e} {'ok' if good else 'FAIL'}")
    # spin and permutation labels: a 6-site ring (C6 rotation as the translation, a reflection as C2')
    n = 6
    K = np.zeros((n, n))
    for i in range(n):
        K[i, (i + 1) % n] = K[(i + 1) % n, i] = 1.0
    V = 2.0 * np.eye(n) + 0.5 * (np.roll(np.eye(n), 1, 1) + np.roll(np.eye(n), -1, 1))
    model = Model(K, V, 4.0, 16)
    perms = {"a1": np.roll(np.arange(n), 1), "a2": np.arange(n), "C2'": (-np.arange(n)) % n}
    spec = spectrum(model, (3, 3), 12, True, perms)
    s2_ok = np.all(np.abs(spec["S2"] - np.round(spec["S2"])) < 1e-8) and np.all(
        np.isin(np.round(spec["S2"]), [0, 2, 6, 12]))
    ok &= bool(s2_ok)
    print(f"6-ring spectrum: S(S+1) = {np.round(spec['S2'], 6).tolist()} {'ok' if s2_ok else 'FAIL'}")
    # S_z != 0 sectors: S = 1/2, 3/2 at N - 1 (S_z = 1/2); S = 1, 2, 3 at S_z = 1; and the multiplets of the S_z = 0
    # levels (energies from the ground sector's reference) recur at S_z = 1 with the same S(S+1)
    for s_, allowed in (((3, 2), [0.75, 3.75]), ((4, 2), [2.0, 6.0, 12.0])):
        sp_ = spectrum(model, s_, 10, True, perms, ref=spec["ref"])
        good = bool(np.all(np.min(np.abs(sp_["S2"][:, None] - np.array(allowed)[None]), axis=1) < 1e-8))
        if s_ == (4, 2):
            trip = spec["energy"][np.abs(spec["S2"] - 2) < 1e-6]
            good &= bool(np.allclose(np.sort(sp_["energy"][np.abs(sp_["S2"] - 2) < 1e-6])[:2], np.sort(trip)[:2]))
        ok &= good
        print(f"6-ring sector {s_}: S(S+1) = {np.round(sp_['S2'], 6).tolist()} {'ok' if good else 'FAIL'}")
    print("all ok" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("yml", nargs="?")
    p.add_argument("--ops")
    p.add_argument("-o", "--output")
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--symmetry", help="ppp_tube.py symmetry file (site permutations) for the spectrum labels")
    p.add_argument("--spectrum", type=int, default=0, help="number of low-lying states of the ground sector")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.yml and args.ops and args.output):
        p.error("yml, --ops and -o are required")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

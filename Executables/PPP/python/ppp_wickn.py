#!/usr/bin/env python3
"""General Wick engine: correlators of multi-fermion operators of one configuration (charge basis).

For a fixed auxiliary field the fermions are free, so the correlator of any product of fermion fields is a
determinant of propagator elements. This module evaluates

    C_ij(s, tau) = < O_i(s + tau) O_j^+(s) >

for operators O^+ that are linear combinations of ordered products of fields c, c^+ (both spins) on a window of
orbitals, the one-point functions <O(t)>, <O^+(t)>, and three-point functions <O_i(s + T) X(s + tau) O_j^+(s)> with a
one-body insertion X between bosonic operators (correlator3: transition matrix elements). ppp_wick.py does the same for two fields; this module
reproduces it and extends it to any number of fields (one-body, excitons, pairs, trions, triplet pairs, charged
sectors). Every formula is checked against exact Fock-space traces in test_ppp_wickn.py.

Input: window-projected propagators of one configuration
  G = M_p^-1, the Grassmann propagator <psi(t) psibar(t')> of the particle species (spin-up electrons) of NSL's
  HubbardExp fermion matrix: G(t, t') = <c(t) c^+(t')> for t > t', -<c^+(t') c(t)> for t < t', G(t, t) = <c c^+>.
  The auxiliary field couples to the charge, so both spins see the same field (and mu): the spin-down propagator
  equals G for any mu, offset or imaginary mu. With window orbitals v_a (columns of V, possibly complex),
  c^+_a = sum_x v_a(x) c^+_x and c_a = sum_x conj(v_a(x)) c_x, the blocks are
      F[k, tau] = V^+ G((s_k + tau) mod Nt, s_k) V      (n_src, Nt, m, m)   NSL eigenbasis: invM[t,<s>]
      B[k, tau] = V^+ G(s_k, (s_k + tau) mod Nt) V      (n_src, Nt, m, m)   NSL eigenbasis: invM[<s>,t]
      E[t]      = V^+ G(t, t) V                          (Nt, m, m)          NSL eigenbasis: invM[t,t]
  blocks_from_G builds them from a full M^-1 (tests, small systems).

Operators
  An Operator is a list of terms (coefficient, fields); a field is (dag, spin, a) with dag = 1 for c^+, spin 0 (up)
  or 1 (down) and a the window orbital. Fields are ordered left to right. Operators are given in source form O^+
  (the one that creates the state); the sink operator is O = (O^+)^+ (Operator.dagger). Builders return spin
  multiplets {M: Operator} of definite total S: c^+_sigma transforms as |1/2, sigma>, an annihilator enters through
  the time-reversed spinor (c_down, -c_up), which also transforms as |1/2, +-1/2>, and products are coupled with
  Clebsch-Gordan coefficients.

Evaluation of one ordered product f_1 ... f_n with k annihilators and k creators of each spin:
    <f_1 ... f_n> = sgn(sigma) (-1)^(k(k-1)/2) det B,
  sigma the permutation that moves the annihilators (in order) in front of the creators (in order), and B[p, q]
  (annihilator p: orbital a, spin alpha, time t_p; creator q: orbital b, spin beta, time t_q) = delta_{alpha beta}
  times V^+ G(t_p, t_q) V [a, b] if t_p != t_q, and at equal times E(t)[a, b] if the annihilator stands left of the
  creator (<c c^+>), (E(t) - 1)[a, b] if it stands right (-<c^+ c>^T; ppp_wick.backward_equal_time).
  The correlator writes the sink fields (time s + tau) left of the source fields (time s); at tau = 0 the equal-time
  rule applies across them, so the stored value is the operator-ordered <O_i O_j^+> (contact terms included).
  Wrap: for s + tau >= Nt the sink time is taken mod Nt; each fermion line between sink and source then carries the
  antiperiodic sign, and their number has the parity of the number of sink fields, so the physical (cyclic-trace)
  correlator is the Grassmann value times (-1)^(n_sink) when wrapped. Even operators need no sign.
  The result is the full correlator (disconnected parts included); for operators with the quantum numbers of the
  vacuum the analysis subtracts <O_i><O_j^+> (expectation()).
"""

from fractions import Fraction
from math import factorial, sqrt

import numpy as np

HALF = Fraction(1, 2)


# --- operators ------------------------------------------------------------------------------------------------------

class Operator:
    """sum of coefficient * (ordered product of fields (dag, spin, orbital)); identical products are merged"""

    __slots__ = ("terms",)

    def __init__(self, terms=()):
        acc = {}
        for c, fields in terms:
            f = tuple((int(d), int(s), int(a)) for d, s, a in fields)
            if _pauli_zero(f):
                continue
            acc[f] = acc.get(f, 0) + complex(c)
        self.terms = [(c, f) for f, c in acc.items() if c != 0]

    def dagger(self):
        return Operator([(np.conj(c), tuple((1 - d, s, a) for d, s, a in reversed(f))) for c, f in self.terms])

    def __add__(self, other):
        return Operator(self.terms + other.terms)

    def __sub__(self, other):
        return self + (-1) * other

    def __rmul__(self, x):
        return Operator([(x * c, f) for c, f in self.terms])

    def __mul__(self, x):
        return x * self

    def __matmul__(self, other):
        """operator product self . other"""
        return Operator([(c1 * c2, f1 + f2) for c1, f1 in self.terms for c2, f2 in other.terms])

    def __len__(self):
        return len(self.terms)

    def charge(self):
        """number of electrons added (creators - annihilators); all terms must agree"""
        q = {sum(2 * d - 1 for d, _, _ in f) for _, f in self.terms}
        if len(q) != 1:
            raise ValueError(f"operator without definite charge: {sorted(q)}")
        return q.pop()

    def sz2(self):
        """2 S_z added; all terms must agree"""
        m = {sum((2 * d - 1) * (1 - 2 * s) for d, s, _ in f) for _, f in self.terms}
        if len(m) != 1:
            raise ValueError(f"operator without definite S_z: {sorted(m)}")
        return m.pop()

    def parity(self):
        """number of fields mod 2; all terms must agree"""
        p = {len(f) % 2 for _, f in self.terms}
        if len(p) != 1:
            raise ValueError("operator without definite fermion parity")
        return p.pop()


def _pauli_zero(f):
    """True if the product vanishes because a field occurs twice and its conjugate not at all (it then anticommutes
    with every other field of the product, and its square is zero)"""
    seen = set(f)
    return len(seen) < len(f) and any(f.count(x) > 1 and (1 - x[0], x[1], x[2]) not in seen for x in seen)


def create(a, spin):
    return Operator([(1.0, ((1, spin, a),))])


def annihilate(a, spin):
    return Operator([(1.0, ((0, spin, a),))])


def clebsch_gordan(j1, m1, j2, m2, J, M):
    """<j1 m1 j2 m2 | J M> (Condon-Shortley); arguments integers or half-integers (Fraction)"""
    j1, m1, j2, m2, J, M = (Fraction(x) for x in (j1, m1, j2, m2, J, M))
    if m1 + m2 != M or not abs(j1 - j2) <= J <= j1 + j2 or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    f = lambda x: factorial(int(x))                                     # noqa: E731
    pre = sqrt((2 * J + 1) * f(J + j1 - j2) * f(J - j1 + j2) * f(j1 + j2 - J) / f(j1 + j2 + J + 1))
    pre *= sqrt(f(J + M) * f(J - M) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2))
    s = 0.0
    for k in range(0, int(j1 + j2 - J) + 1):
        args = (k, j1 + j2 - J - k, j1 - m1 - k, j2 + m2 - k, J - j2 + m1 + k, J - j1 - m2 + k)
        if min(args) < 0:
            continue
        s += (-1) ** k / np.prod([float(f(x)) for x in args])
    return pre * s


class Multiplet(dict):
    """spin multiplet {M: Operator} (M a Fraction) of total spin S"""

    def __init__(self, S, comps):
        super().__init__(comps)
        self.S = Fraction(S)


def creator_spinor(a):
    """(c^+_{a,up}, c^+_{a,down}) as |1/2, +-1/2>"""
    return Multiplet(HALF, {HALF: create(a, 0), -HALF: create(a, 1)})


def annihilator_spinor(a):
    """time-reversed annihilators (c_{a,down}, -c_{a,up}) as |1/2, +-1/2>: removing an electron (adding a hole)"""
    return Multiplet(HALF, {HALF: annihilate(a, 1), -HALF: (-1) * annihilate(a, 0)})


def couple(m1, m2, S):
    """[m1 x m2]^S: components M = sum_{m1 + m2 = M} <S1 m1 S2 m2 | S M> m1[m1] . m2[m2] (product in this order)"""
    S = Fraction(S)
    comps = {}
    M = -S
    while M <= S:
        op = Operator()
        for x1, o1 in m1.items():
            x2 = M - x1
            if x2 in m2:
                cg = clebsch_gordan(m1.S, x1, m2.S, x2, S, M)
                if cg != 0:
                    op = op + cg * (o1 @ m2[x2])
        comps[M] = op
        M += 1
    return Multiplet(S, comps)


def exciton(c, v, S):
    """[c^+_c x ~c_v]^S: an electron into orbital c, a hole in orbital v; S = 0 (singlet) or 1 (triplet).
    S = 0 is -(c^+_{c up} c_{v up} + c^+_{c down} c_{v down}) / sqrt 2; S = 1, M = 1 is c^+_{c up} c_{v down}."""
    return couple(creator_spinor(c), annihilator_spinor(v), S)


def pair(a, b, S, kind="pp"):
    """two added electrons (kind pp: [c^+_a x c^+_b]^S) or two holes (hh: [~c_a x ~c_b]^S); S = 0 or 1"""
    sp = creator_spinor if kind == "pp" else annihilator_spinor
    return couple(sp(a), sp(b), S)


def triplet_pair(c1, v1, c2, v2, S):
    """two triplet excitons (c1, v1), (c2, v2) coupled to total S = 0, 1, 2 (1TT, 3TT, 5TT)"""
    return couple(exciton(c1, v1, 1), exciton(c2, v2, 1), S)


def trion(c, v, extra, S, S_exciton=0, sign=-1):
    """exciton (c, v; S_exciton) and one extra carrier coupled to S = 1/2 (or 3/2): sign = -1 an extra hole in orbital
    `extra` (X+, two holes and one electron), sign = +1 an extra electron (X-)"""
    sp = annihilator_spinor if sign < 0 else creator_spinor
    return couple(exciton(c, v, S_exciton), sp(extra), S)


def charge_conjugate(op, P):
    """image of op under the spin-preserving particle-hole map C: c_{x up} -> s_x c^+_{x down},
    c_{x down} -> -s_x c^+_{x up} (s_x the sublattice sign). In the window, C c_{a up} C^-1 = sum_b P[a, b] c^+_{b down}
    with P = window_ph_matrix(V, s); creators map with conj(P). On a bipartite lattice at mu = 0 this maps the
    configuration phi to -phi (q -> -q), so <C(X) C(Y)>[phi] = <X Y>[-phi] per configuration."""
    m = P.shape[0]
    result = Operator()
    for c, f in op.terms:
        term = Operator([(c, ())])
        for d, s, a in f:
            sign = 1.0 if s == 0 else -1.0
            img = Operator([(sign * (np.conj(P[a, b]) if d else P[a, b]), ((1 - d, 1 - s, b),))
                            for b in range(m) if P[a, b] != 0])
            term = term @ img
        result = result + term
    return result


def window_ph_matrix(V, s, tol=1e-10):
    """P[a, b] with s * conj(v_a) = sum_b P[a, b] v_b; raises if the window is not closed under this map"""
    W = s[:, None] * np.conj(V)
    P = (np.conj(V).T @ W).T                       # P[a, b] = <v_b | s conj(v_a)>
    if np.max(np.abs(V @ P.T - W)) > tol:
        raise ValueError("the window is not closed under the particle-hole map")
    P[np.abs(P) < tol] = 0
    return P


# --- propagator blocks -------------------------------------------------------------------------------------------------

def blocks_from_G(G, V, sources):
    """(F, B, E) of one configuration from the full M^-1 reshaped to (Nt, Nx, Nt, Nx) and the window V (Nx, m)"""
    Nt = G.shape[0]
    Vh = np.conj(V).T
    F = np.array([[Vh @ G[(s + t) % Nt, :, s, :] @ V for t in range(Nt)] for s in sources])
    B = np.array([[Vh @ G[s, :, (s + t) % Nt, :] @ V for t in range(Nt)] for s in sources])
    E = np.array([Vh @ G[t, :, t, :] @ V for t in range(Nt)])
    return F, B, E


# --- contraction plans ---------------------------------------------------------------------------------------------------

def _permutation_sign(order):
    """sign of the permutation that sorts `order` (a list of distinct integers)"""
    order = list(order)
    sign = 1
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if order[i] > order[j]:
                sign = -sign
    return sign


# entry types of B: 0 F (annihilator at sink, creator at source), 1 B (annihilator at source, creator at sink),
# 2 E(t) and 3 E(t) - 1 (both at the sink time), 4 E(s) and 5 E(s) - 1 (both at the source time)
def _term_pair(fs, fo):
    """((k_up, k_down), sign, [(types, a, b) per spin]) of <(sink fields fs)(source fields fo)>, or None if it
    vanishes by charge or spin. Annihilators and creators are ordered by spin (stably), so that B is block diagonal
    and det B = det B_up det B_down; sigma moves the product into the order (annihilators up, down, creators up, down)."""
    fields = [(d, s, a, 0) for d, s, a in fs] + [(d, s, a, 1) for d, s, a in fo]    # where: 0 sink, 1 source
    ann = [[i for i, f in enumerate(fields) if f[0] == 0 and f[1] == s] for s in (0, 1)]
    cre = [[i for i, f in enumerate(fields) if f[0] == 1 and f[1] == s] for s in (0, 1)]
    if len(ann[0]) != len(cre[0]) or len(ann[1]) != len(cre[1]):
        return None
    k = len(ann[0]) + len(ann[1])
    sign = _permutation_sign(ann[0] + ann[1] + cre[0] + cre[1]) * (-1) ** (k * (k - 1) // 2)
    blocks = []
    for s in (0, 1):
        ks = len(ann[s])
        types = np.empty((ks, ks), np.int64)
        a = np.empty((ks, ks), np.int64)
        b = np.empty((ks, ks), np.int64)
        for p, i in enumerate(ann[s]):
            _, _, ap, wp = fields[i]
            for q, j in enumerate(cre[s]):
                _, _, bq, wq = fields[j]
                a[p, q], b[p, q] = ap, bq
                if wp == 0 and wq == 1:
                    types[p, q] = 0
                elif wp == 1 and wq == 0:
                    types[p, q] = 1
                elif wp == 0:
                    types[p, q] = 2 if i < j else 3
                else:
                    types[p, q] = 4 if i < j else 5
        blocks.append((types, a, b))
    return (len(ann[0]), len(ann[1])), sign, blocks


class Plan:
    """contraction plan of <O_i(s + tau) O_j^+(s)> for operator lists given in source form (sinks: their daggers);
    independent of the configuration, so it is built once and evaluated on every configuration"""

    def __init__(self, sinks, sources):
        self.n_i, self.n_j = len(sinks), len(sources)
        self.parity = np.array([op.parity() if len(op) else 0 for op in sinks])
        groups = {}
        for i, op_i in enumerate(sinks):
            sink = op_i.dagger()
            for j, op_j in enumerate(sources):
                for ci, fs in sink.terms:
                    for cj, fo in op_j.terms:
                        r = _term_pair(fs, fo)
                        if r is None:
                            continue
                        ks, sign, blocks = r
                        g = groups.setdefault(ks, ([], [], [], []))
                        g[0].append(ci * cj * sign)
                        g[1].append(i * self.n_j + j)
                        g[2].append(blocks[0])
                        g[3].append(blocks[1])
        # per (k_up, k_down): coefficients, flat (i, j) index, and (types, a, b) arrays (P, k_s, k_s) per spin
        self.groups = {ks: (np.array(g[0]), np.array(g[1]),
                            tuple(np.array([blk[n] for blk in g[2]]).reshape(len(g[0]), ks[0], ks[0]) for n in range(3)),
                            tuple(np.array([blk[n] for blk in g[3]]).reshape(len(g[0]), ks[1], ks[1]) for n in range(3)))
                       for ks, g in groups.items()}

    def n_term_pairs(self):
        return sum(len(g[0]) for g in self.groups.values())


def _times(F, E, taus):
    """the tau (time slices) of the second axis of F and B: all Nt of them unless `taus` lists them"""
    taus = np.arange(len(E)) if taus is None else np.asarray(taus)
    if F.shape[1] != len(taus):
        raise ValueError(f"the blocks have {F.shape[1]} values of tau, expected {len(taus)}")
    return taus


def _stack(F, B, E, sources, taus):
    """Z[type, a, b, k, tau]: the six entry types of B on every (source, tau)"""
    m = E.shape[-1]
    sources = np.asarray(sources)
    tt = (sources[:, None] + taus[None, :]) % len(E)
    Et = E[tt]                                                  # (n_src, n_tau, m, m)
    Es = np.broadcast_to(E[sources][:, None], Et.shape)
    I = np.eye(m)
    Bfix = B.copy()
    Bfix[:, taus == 0] = (E[sources] - I)[:, None]              # tau = 0: annihilator at the source, creator left of it
    Z = np.stack([F, Bfix, Et, Et - I, Es, Es - I])
    return np.ascontiguousarray(np.moveaxis(Z, (1, 2), (3, 4)))  # (6, m, m, n_src, n_tau)


def batched_det(M):
    """determinants of the last two axes. Explicit formulas for k <= 3; numpy's LU otherwise, where an exactly singular
    complex matrix can give 0/0 = nan (its phase): such entries are set to 0 (inputs are checked to be finite)."""
    k = M.shape[-1]
    if k == 0:
        return np.ones(M.shape[:-2], M.dtype)
    if k == 1:
        return M[..., 0, 0]
    if k == 2:
        return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    if k == 3:
        return (M[..., 0, 0] * (M[..., 1, 1] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 1])
                - M[..., 0, 1] * (M[..., 1, 0] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 0])
                + M[..., 0, 2] * (M[..., 1, 0] * M[..., 2, 1] - M[..., 1, 1] * M[..., 2, 0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.linalg.det(M)
    return np.where(np.isnan(d), 0, d)


def _slices(n, ks, points, limit=2 ** 28):
    """slices of n term pairs with (k_up, k_down) = ks whose gathered matrices, k x k on `points` (source, tau), stay
    below `limit` bytes"""
    step = max(16, limit // (16 * max(max(ks), 1) ** 2 * points))
    return [slice(lo, lo + step) for lo in range(0, n, step)]


def _det(Z, blk, sl):
    """determinants (P, n_src, Nt) of one spin block of the term pairs sl"""
    types, a, b = (x[sl] for x in blk)
    if types.shape[1] == 0:
        return 1.0
    M = Z[types, a, b]                                          # (P, k, k, n_src, Nt)
    return batched_det(np.moveaxis(M, (1, 2), (3, 4)))


def correlator(plan, F, B, E, sources, average=True, taus=None):
    """C[i, j, k, tau] = <O_i(s_k + tau) O_j^+(s_k)> (physical, wrap sign included), or its mean over the sources
    (shape (n_i, n_j, Nt)) for average = True. taus: F, B and the result only at these tau (time slices, 0 <= tau < Nt)"""
    taus = _times(F, E, taus)
    n_src, n_tau = F.shape[:2]
    if not (np.isfinite(F).all() and np.isfinite(B).all() and np.isfinite(E).all()):
        raise ValueError("non-finite propagator blocks")
    Z = _stack(F, B, E, sources, taus)
    out = np.zeros((plan.n_i * plan.n_j, n_src, n_tau), complex)
    for ks, (coef, idx, up, down) in plan.groups.items():
        for sl in _slices(len(coef), ks, n_src * n_tau):
            d = _det(Z, up, sl) * _det(Z, down, sl)
            np.add.at(out, idx[sl], coef[sl, None, None] * d)
    out = out.reshape(plan.n_i, plan.n_j, n_src, n_tau)
    wrapped = (np.asarray(sources)[:, None] + taus[None, :]) >= len(E)
    out = np.where(wrapped[None, None] & (plan.parity[:, None, None, None] == 1), -out, out)
    return out.mean(axis=2) if average else out


def expectation(ops, E):
    """(<O_i(t)>, <O_i^+(t)>) averaged over all time slices t, from E[t] = V^+ G(t, t) V; shape (2, n)"""
    return one_point(ops, E).mean(axis=-1)


def disconnected_shift(a, b, sources):
    """D_all - D_src, (n_i, n_j, Nt), of one configuration, from its one-point functions a[i, t] = <O_i(t)> and
    b[j, t] = <O_j^+(t)> (one_point). correlator() contains the fully disconnected part <O_i(s + tau)><O_j^+(s)> averaged
    over the source slices s (D_src); adding this shift replaces it by its average over all time slices t (D_all):
    the same expectation (time translation), less noise. Only bosonic operators have one-point functions, so no wrap
    sign enters. The connected part keeps its source average."""
    Nt = a.shape[1]
    tt = (np.arange(Nt)[:, None] + np.arange(Nt)[None, :]) % Nt          # [tau, t] -> t + tau
    d_all = np.einsum("iut,jt->iju", a[:, tt], b) / Nt
    src = np.asarray(sources)
    ts = (np.arange(Nt)[:, None] + src[None, :]) % Nt                     # [tau, k] -> s_k + tau
    d_src = np.einsum("iuk,jk->iju", a[:, ts], b[:, src]) / len(src)
    return d_all - d_src


# --- source operators whose carriers see the field -----------------------------------------------------------------------
# A dressed source operator O_j^+(s; a) is O_j^+(s) with every field of it multiplied, site by site, by a factor that
# depends on the auxiliary field of its own time slice s, kept to first order in the strength a:
#     electron:  c^+_b -> sum_x v_b(x) (1 + a u(x)) c^+_x         u(x) = i d_s(x) / delta
#     hole:      c_a   -> sum_x conj(v_a(x)) (1 - a u(x)) c_x      d_s(x) = phi(s, x) - mean_x phi(s, x)
# Under the path integral -i phi / delta stands for the potential V q of the charges, so a (units of 1/energy, like
# delta) says how strongly the amplitude of a carrier reacts to the potential at its own site. The mean over the sites
# couples only to the total charge and would add noise. Dressed and plain sources give the same energies.
#     <O_i(s + tau) O_j^+(s; a)> = C_ij(tau) + a K_ij(tau),   K = correlator_dressed(...),   C = correlator(...)
# K is the first derivative of the determinants of C under
#     F -> F + (i a / delta) V^+ G(s + tau, s) d_s V,    B -> B - (i a / delta) V^+ d_s G(s, s + tau) V
# and, for two fields of the source, E(s) -> E(s) + (i a / delta) V^+ (G(s, s) d_s - d_s G(s, s)) V. The blocks are
# the datasets eigenbasis/particle/dressed/ of the propagator program (measurements: dressedSources: true):
#     Fd[k, tau] = V^+ G((s_k + tau) mod Nt, s_k) d_s V   (n_src, Nt, m, m)   dressed/invM[t,<s>]
#     Bd[k, tau] = V^+ d_s G(s_k, (s_k + tau) mod Nt) V   (n_src, Nt, m, m)   dressed/invM[<s>,t]
#     D[k]       = V^+ d_s V                              (n_src, m, m)       dressed/d[<s>]  (contact term at tau = 0)


def dressed_blocks_from_G(G, V, sources, phi):
    """(Fd, Bd, D) of one configuration from the full M^-1 (as blocks_from_G) and its field phi (Nt, Nx)"""
    Nt = G.shape[0]
    Vh = np.conj(V).T
    d = phi - phi.mean(axis=1, keepdims=True)
    Fd = np.array([[Vh @ G[(s + t) % Nt, :, s, :] @ (d[s][:, None] * V) for t in range(Nt)] for s in sources])
    Bd = np.array([[(Vh * d[s][None, :]) @ G[s, :, (s + t) % Nt, :] @ V for t in range(Nt)] for s in sources])
    return Fd, Bd, np.array([(Vh * d[s][None, :]) @ V for s in sources])


def correlator_dressed(plan, F, B, E, Fd, Bd, D, sources, delta, average=True, taus=None):
    """K[i, j, k, tau] = d/da <O_i(s_k + tau) O_j^+(s_k; a)> at a = 0, conventions and shapes of correlator(). With
    taus the element tau = 0 must be among them (the equal-time blocks of the source slice)"""
    taus = _times(F, E, taus)
    n_src, n_tau = F.shape[:2]
    zero = int(np.flatnonzero(taus == 0)[0])
    if not all(np.isfinite(x).all() for x in (F, B, E, Fd, Bd, D)):
        raise ValueError("non-finite propagator blocks")
    Z = _stack(F, B, E, sources, taus)
    u = 1j / delta
    Bu = -u * Bd
    Bu[:, zero] = -u * (Bd[:, zero] - D)                        # tau = 0: V^+ d (G(s, s) - 1) V, as in _stack
    Es = np.broadcast_to(u * (Fd[:, zero] - Bd[:, zero])[:, None], F.shape)   # the same for E(s) and E(s) - 1
    none = np.zeros_like(F)
    Zu = np.stack([u * Fd, Bu, none, none, Es, Es])
    Zu = np.ascontiguousarray(np.moveaxis(Zu, (1, 2), (3, 4)))
    out = np.zeros((plan.n_i * plan.n_j, n_src, n_tau), complex)
    for ks, (coef, idx, up, down) in plan.groups.items():
        for sl in _slices(len(coef), ks, n_src * n_tau):
            M, X = ([_gather3(z, blk, sl) for blk in (up, down)] for z in (Z, Zu))
            det = [1.0 if m is None else batched_det(m) for m in M]
            val = 0.0
            for a, b in ((0, 1), (1, 0)):
                if M[a] is not None:
                    val = val + _det_derivative(M[a], X[a]) * det[b]
            np.add.at(out, idx[sl], coef[sl, None, None] * val)
    out = out.reshape(plan.n_i, plan.n_j, n_src, n_tau)
    wrapped = (np.asarray(sources)[:, None] + taus[None, :]) >= len(E)
    out = np.where(wrapped[None, None] & (plan.parity[:, None, None, None] == 1), -out, out)
    return out.mean(axis=2) if average else out


def one_point_dressed(ops, E, Fd, Bd, sources, delta):
    """d/da <O_j^+(s_k; a)> at a = 0, shape (n, n_src): a times it joins <O_j^+> in the vacuum subtraction"""
    Es, m = E[np.asarray(sources)], E.shape[-1]
    Z = np.stack([Es, Es - np.eye(m)])
    X = (1j / delta) * (Fd[:, 0] - Bd[:, 0])
    out = np.zeros((len(ops), len(Es)), complex)
    for j, op in enumerate(ops):
        for c, f in op.terms:
            r = _term_pair(f, ())
            if r is None:
                continue
            _, sign, blocks = r
            M = [np.moveaxis(Z[types - 2, :, a, b], 2, 0) for types, a, b in blocks]
            Mu = [X[:, a, b] for _, a, b in blocks]
            for i in (0, 1):
                if len(blocks[i][0]):
                    out[j] += c * sign * _det_derivative(M[i], Mu[i]) * batched_det(M[1 - i])
    return out


# --- three-point functions with a one-body insertion ----------------------------------------------------------------
# C3[i, x, j, T, tau] = 1/n_src sum_s <O_i(s + T) X_x(s + tau) O_j^+(s)>, 0 < tau < T, for bosonic operators O (given
# as for Plan) and one-body insertions X = sum_sigma sum_ab x_ab c^+_{a sigma} c_{b sigma} + const on the window.
# Per configuration Wick's theorem splits it into (i) the loop of X, <X(s + tau)> times the 2-point contraction, and
# (ii) the 2-point contractions with one line G(p, q) replaced by G(p, ins) x G(ins, q), i.e. d/dl of the 2-point
# determinants under G -> G + l G(., ins) x G(ins, .) (exact: a sum over columns of determinants). So the 2-point plan
# is reused and the m^2 terms of X never multiply the terms of the operators. The blocks between the three times come
# from the stored source blocks when the sink time s + T is itself a source slice (evenly spaced sources: T a multiple
# of their spacing): G(sink, ins) = B[k', ins - s_k'], G(ins, sink) = F[k', ins - s_k'] for s_k' = s + T.


def sink_sources(sources, Nt, Ts):
    """k'[k, iT]: index of the source slice s_k + T (mod Nt); raises if it is not a source slice"""
    src = [int(x) % Nt for x in sources]
    kp = np.empty((len(src), len(Ts)), np.int64)
    for k, s in enumerate(src):
        for iT, T in enumerate(Ts):
            t = (s + int(T)) % Nt
            if t not in src:
                raise ValueError(f"sink time {s} + {T} is not a source slice: T must be a multiple of the source spacing")
            kp[k, iT] = src.index(t)
    return kp


def _det_derivative(M, D):
    """d/dl det(M + l D) at l = 0 over the last two axes: the sum over columns j of det(M with column j from D)"""
    out = 0
    for j in range(M.shape[-1]):
        Mj = M.copy()
        Mj[..., :, j] = D[..., :, j]
        out = out + batched_det(Mj)
    return out


def _gather3(Z, blk, sl):
    """contraction matrices (P, n_src, nT, ntau, k, k) of one spin block of the term pairs sl, or None if k = 0"""
    types, a, b = (x[sl] for x in blk)
    if types.shape[1] == 0:
        return None
    return np.moveaxis(Z[types, a, b], (1, 2), (-2, -1))


def correlator3(plan, F, B, E, sources, Ts, xs, consts=None, average=True, chunk=128):
    """C3[i, x, j, iT, tau] = <O_i(s + T) X_x(s + tau) O_j^+(s)> averaged over the sources s (average=True; else with
    a source axis after j), shape (n_i, n_x, n_j, len(Ts), max(Ts) + 1), zero unless 0 < tau < T. plan = Plan(sinks,
    sources) of bosonic operators; xs[x] (m, m): X_x = sum_sigma sum_ab xs[x][a, b] c^+_a c_b + consts[x]."""
    n_src, Nt, m, _ = F.shape
    if np.any(plan.parity != 0):
        raise ValueError("three-point functions need bosonic operators")
    if not (np.isfinite(F).all() and np.isfinite(B).all() and np.isfinite(E).all()):
        raise ValueError("non-finite propagator blocks")
    Ts = [int(T) for T in Ts]
    kp = sink_sources(sources, Nt, Ts)
    src = np.asarray(sources) % Nt
    nT, ntau = len(Ts), max(Ts) + 1
    tau, Tarr = np.arange(ntau), np.array(Ts)
    I = np.eye(m)
    shape = (n_src, nT, ntau, m, m)
    # 2-point blocks at (k, T): sink s_k + T, source s_k (entry types as in _term_pair)
    k_idx = np.arange(n_src)[:, None]
    F_T, B_T = F[k_idx, Tarr[None, :]], B[k_idx, Tarr[None, :]]           # (n_src, nT, m, m)
    E_snk = E[src[kp]]
    E_src = np.broadcast_to(E[src][:, None], F_T.shape)
    Z2 = np.stack([F_T, B_T, E_snk, E_snk - I, E_src, E_src - I])          # (6, n_src, nT, m, m)
    Z2 = np.ascontiguousarray(np.moveaxis(np.broadcast_to(Z2[:, :, :, None], (6,) + shape), (4, 5), (1, 2)))
    # blocks to and from the insertion at (k, T, tau)
    u = (tau[None, :] - Tarr[:, None]) % Nt                                 # ins - sink (nT, ntau)
    G_snk_ins = B[kp[:, :, None], u[None]]                                  # (n_src, nT, ntau, m, m)
    G_ins_snk = F[kp[:, :, None], u[None]]
    G_ins_src = np.broadcast_to(F[:, None, :ntau], shape)
    G_src_ins = np.broadcast_to(B[:, None, :ntau], shape)
    E_ins = E[(src[:, None] + tau[None, :]) % Nt]                           # (n_src, ntau, m, m)
    valid = (tau[None, :] > 0) & (tau[None, :] < Tarr[:, None])             # (nT, ntau)
    consts = np.zeros(len(xs)) if consts is None else np.asarray(consts, complex)
    out = np.zeros((plan.n_i * plan.n_j, len(xs), n_src, nT, ntau), complex)
    for x, X in enumerate(xs):
        X = np.asarray(X)
        # loop: <X> = 2 sum_ab x_ab <c^+_a c_b> + const, <c^+_a c_b> = delta_ab - E[b, a]
        loop = 2 * (np.trace(X) - np.einsum("ab,kuba->ku", X, E_ins)) + consts[x]           # (n_src, ntau)
        loop = loop[:, None, :]
        d_ss = G_snk_ins @ X @ G_ins_src
        d_rr = G_src_ins @ X @ G_ins_snk
        d_s = G_snk_ins @ X @ G_ins_snk
        d_r = G_src_ins @ X @ G_ins_src
        Zd = np.ascontiguousarray(np.moveaxis(np.stack([d_ss, d_rr, d_s, d_s, d_r, d_r]), (4, 5), (1, 2)))
        for ks, (coef, idx, up, down) in plan.groups.items():
            for lo in range(0, len(coef), chunk):
                sl = slice(lo, lo + chunk)
                Mu, Md = _gather3(Z2, up, sl), _gather3(Z2, down, sl)
                du = 1.0 if Mu is None else batched_det(Mu)
                dd = 1.0 if Md is None else batched_det(Md)
                val = loop * du * dd
                if Mu is not None:
                    val = val + _det_derivative(Mu, _gather3(Zd, up, sl)) * dd
                if Md is not None:
                    val = val + du * _det_derivative(Md, _gather3(Zd, down, sl))
                val = np.broadcast_to(val, (len(coef[sl]), n_src, nT, ntau))
                np.add.at(out[:, x], idx[sl], coef[sl, None, None, None] * val)
    out = np.where(valid[None, None, None], out, 0)
    out = np.moveaxis(out.reshape(plan.n_i, plan.n_j, len(xs), n_src, nT, ntau), 2, 1)   # (i, x, j, k, T, tau)
    return out.mean(axis=3) if average else out


def one_point(ops, E):
    """(<O_i(t)>, <O_i^+(t)>) on every time slice t, from E[t] = V^+ G(t, t) V; shape (2, n, Nt)"""
    Nt, m, _ = E.shape
    I = np.eye(m)
    res = np.zeros((2, len(ops), Nt), complex)
    for i, op in enumerate(ops):
        for row, o in enumerate((op.dagger(), op)):
            total = np.zeros(Nt, complex)
            for c, f in o.terms:
                r = _term_pair(f, ())
                if r is None:
                    continue
                _, sign, blocks = r
                Z = np.stack([E, E - I])                        # types 2, 3 -> 0, 1 (all fields at one time)
                val = c * sign
                for types, a, b in blocks:
                    if types.shape[0]:
                        val = val * batched_det(np.moveaxis(Z[types - 2, :, a, b], 2, 0))
                total += val
            res[row, i] = total
    return res


# --- operator-set files ----------------------------------------------------------------------------------------------
# An operator set (input of ppp_reduce_wick.py) is an h5 file:
#   attrs: version, m (window size)
#   window/eigenvectors          (Nx, m), optional: checked against <name>/Meta/propagator/eigenbasis/eigenvectors
#   adapted_basis                (m, m), optional (ppp_opset.adapted_window): the operators are written in the orbitals
#                                (measured window) @ U, which window/eigenvectors then holds; ppp_reduce_wick.py
#                                rotates the measured propagator blocks to them (U^+ G U)
#   sectors/<name>/labels        (n,) operator labels; charge, twoS, twoM (n,) quantum numbers (twoS = -1: unknown)
#   sectors/<name>/op<i>/coef    (T,) complex;  sectors/<name>/op<i>/fields  (T, L, 3) int (dag, spin, orbital)
# The correlator matrix of a sector pairs every operator with every other; the operators of a sector should share
# their quantum numbers (charge, S, M, symmetry), so that the matrix is the GEVP input of one channel.

SET_VERSION = 1


def save_operator_set(path, sectors, m, V=None):
    """sectors: {name: [(label, Operator, twoS or None), ...]}; m: window size; V: window vectors (Nx, m) or None"""
    import h5py
    with h5py.File(path, "w") as f:
        f.attrs["version"], f.attrs["m"] = SET_VERSION, int(m)
        if V is not None:
            f["window/eigenvectors"] = np.asarray(V, complex)
        for name, items in sectors.items():
            g = f.create_group(f"sectors/{name}")
            g["labels"] = np.array([lab for lab, _, _ in items], dtype=h5py.string_dtype())
            g["charge"] = np.array([op.charge() for _, op, _ in items], np.int64)
            g["twoM"] = np.array([op.sz2() for _, op, _ in items], np.int64)
            g["twoS"] = np.array([-1 if S is None else int(S) for _, _, S in items], np.int64)
            for i, (_, op, _) in enumerate(items):
                lengths = {len(f_) for _, f_ in op.terms}
                if len(lengths) != 1:
                    raise ValueError(f"{name}/{i}: all terms of an operator must have the same number of fields")
                if max(a for _, f_ in op.terms for _, _, a in f_) >= m:
                    raise ValueError(f"{name}/{i}: orbital index outside the window of {m}")
                g[f"op{i}/coef"] = np.array([c for c, _ in op.terms], complex)
                g[f"op{i}/fields"] = np.array([f_ for _, f_ in op.terms], np.int64).reshape(len(op.terms), lengths.pop(), 3)


def load_adapted_basis(path):
    """U of an operator set written in symmetry-adapted orbitals (see the file format above), or None"""
    import h5py
    with h5py.File(path, "r") as f:
        return f["adapted_basis"][()] if "adapted_basis" in f else None


def rotate_blocks(U, *blocks):
    """U^+ X U on the last two (window) axes of each block: propagators in the orbitals (window) @ U"""
    Uh = np.conj(U).T
    return tuple(Uh @ X @ U for X in blocks)


def load_operator_set(path):
    """{name: (labels, [Operator], dict(charge, twoS, twoM))}, m, V (or None)"""
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        m = int(f.attrs["m"])
        V = f["window/eigenvectors"][()] if "window/eigenvectors" in f else None
        for name, g in f["sectors"].items():
            labels = [s.decode() if isinstance(s, bytes) else str(s) for s in g["labels"][()]]
            ops = [Operator(zip(g[f"op{i}/coef"][()], [tuple(map(tuple, x)) for x in g[f"op{i}/fields"][()]]))
                   for i in range(len(labels))]
            out[name] = (labels, ops, {k: g[k][()] for k in ("charge", "twoS", "twoM")})
    return out, m, V

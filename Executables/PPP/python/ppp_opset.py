#!/usr/bin/env python3
"""Operator sets for ppp_reduce_wick.py on any lattice: multi-fermion operators sorted into symmetry channels.

    python ppp_opset.py chain.yml [--h5 chain.h5] -o ops.h5 [--families exciton tt] [--spins 0 1 2]
                        [--nmax 8] [--emax E] [--null-test] [--symmetry tube_symmetry.h5]

The window is the one measured (`<name>/Meta/propagator/eigenbasis/eigenvectors` of the ensemble file, written by
Executables/Hubbard/propagator with `measurements: type: eigenbasis`), so that the set matches the stored
propagators exactly.

Channels. A channel is one sector of the operator set: operators with the same
  charge q (electrons added), total spin S and component M (M = S, the component with the fewest terms),
  spatial parities: one sign per generator of the lattice's point group (below), and
  C: the eigenvalue of charge conjugation (ppp_wickn.charge_conjugate) for neutral operators on a bipartite
  lattice at mu = 0 whose window is closed under the particle-hole map; otherwise none;
  with --symmetry, the momentum k of the translations (below).
Parities and C are those of the operator (O^+ g = p_g g O^+), so a state O^+|0> has them relative to the ground
state: the channel with q = 0, S = 0, all parities + and C = + is the vacuum channel, whose correlators need the
disconnected part subtracted (ppp_analysis.wick_bins(..., subtract_vacuum=True)).

Point group. Commuting involutions (inversion, two-fold rotations and mirrors through the centroid, along the
coordinate axes or along the principal axes of the positions) that permute the sites and leave K and V invariant;
an independent set of them generates an abelian group whose characters are the parities. Non-abelian groups
(benzene) are represented by such a subgroup.

Translations (--symmetry, a ppp_tube.py symmetry file; periodic lattices such as tubes and tori). The degenerate
levels of the window are rotated into common eigenvectors of the translations a1, a2 (momentum_window; complex
orbitals, stored as the adapted basis): orbital a picks up e^{2 pi i j_g(a) / n_g} under translation g of order n_g.
An operator then has the momentum k_g = sum over its creators of j_g - sum over its annihilators (mod n_g), which a
state O^+|0> has relative to the ground state, and channels are named ..._k<k_a1>.<k_a2>. The involutions of the
file (C2', which maps k to -k) replace the point group of the positions and label only channels with k = -k; C (the
particle-hole map) commutes with translations that keep the sublattices.

Families (operators in source form O^+; window orbitals with eps < 0 are occupied in the non-interacting ground
state, eps > 0 empty, |eps| <= tol both):
  exciton   [c^+_c x ~c_v]^S, S = 0, 1                    energy eps_c - eps_v
  tt        two triplet excitons coupled to S = 0, 1, 2    energy sum of the two
  particle  c^+_a (S = 1/2), a empty                       energy eps_a
  hole      ~c_a (S = 1/2), a occupied                     energy -eps_a
  trion+    [[c^+_c x ~c_v]^Sx x ~c_e]^(1/2), Sx = 0, 1,  energy eps_c - eps_v - eps_e (X+: two holes, an electron;
            e occupied)                                     charge -1)
  trion-    [[c^+_c x ~c_v]^Sx x c^+_e]^(1/2), e empty     energy eps_c - eps_v + eps_e (X-, charge +1)
A channel of a charged trion family shares its quantum numbers with the single carrier (hole or particle) of the same
momentum: give both families (e.g. --families hole trion+) to build the GEVP basis of that sector.
Every operator creates its state forward in tau. The hole operator of an empty orbital (~c_LUMO) is left out although
it has the quantum numbers of the channel: it creates no hole in the non-interacting ground state, its correlator is
that of the occupied partner mirrored, C(beta - tau) (exact at mu = 0 on a bipartite lattice), and in a GEVP it mixes
the electron propagating backward into the other states. The same holds for the particle operator of an occupied
orbital.
Each candidate is projected onto every parity character and C eigenvalue (projectors (1 + p g)/2, (1 + c C)/2).
Within a channel, candidates are ordered by non-interacting energy and kept when they are linearly independent of
the ones already kept (Gram-Schmidt of their normal-ordered coefficients, relative tolerance 1e-6), up to --nmax;
--emax drops candidates above that energy. Each kept operator is scaled to unit norm of its normal-ordered
coefficients.

Degenerate levels (e.g. perylene with uniform hopping: four orbitals at +-kappa) are first rotated into orbitals with
definite parities, with C pairing the empty and occupied partners orbital by orbital (adapted_window). The operators
are built and stored in these orbitals: the set's window/eigenvectors is the adapted window Vw U, and `adapted_basis`
holds U, with which ppp_reduce_wick.py rotates the measured propagator blocks (U^+ G U). Rewriting the operators in the
measured orbitals instead would give each four-field operator up to d^4 terms and the Wick contractions up to d^8 times
the work. Without degenerate levels nothing changes.

--null-test adds, for every (q = 0, S = 0) parity class that has both C channels, a sector `null_<parities>` with
the lowest C = - excitons and the lowest C = + triplet pairs: its off-diagonal block is zero on average when C is a
symmetry (the selection rule of the singlet-fission campaign), the check of the sampling.

Output: ppp_wickn.save_operator_set, plus attrs/generators (names) and per sector attrs: parities, C (+1, -1 or 0
for none), vacuum (0/1), families, energies (non-interacting energies of the operators).
"""

import argparse
import itertools
import os
import sys
from fractions import Fraction

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_ed  # noqa: E402
import ppp_reduce as r1  # noqa: E402
import ppp_wickn as wn  # noqa: E402

HALF = Fraction(1, 2)

# --- point group -------------------------------------------------------------------------------------------------------

_ELEMENTS = [("i", (-1, -1, -1)), ("C2x", (1, -1, -1)), ("C2y", (-1, 1, -1)), ("C2z", (-1, -1, 1)),
             ("sx", (-1, 1, 1)), ("sy", (1, -1, 1)), ("sz", (1, 1, -1))]


def _site_permutation(p, q, tol):
    """perm with q[i] = p[perm[i]], or None"""
    perm = np.empty(len(p), int)
    for i in range(len(p)):
        d = np.linalg.norm(p - q[i], axis=1)
        j = int(np.argmin(d))
        if d[j] > tol:
            return None
        perm[i] = j
    return perm if len(set(perm.tolist())) == len(p) else None


def perm_matrix(perm):
    """P with P[perm[i], i] = 1: site i -> site perm[i] (c^+_i -> c^+_perm[i])"""
    n = len(perm)
    P = np.zeros((n, n))
    P[perm, np.arange(n)] = 1.0
    return P


def symmetry_generators(pos, K, V, tol=1e-6):
    """independent commuting involutions [(name, perm)] that leave K and V invariant (see the module doc)"""
    pos = np.asarray(pos, float)
    if pos.shape[1] < 3:
        pos = np.column_stack([pos, np.zeros((len(pos), 3 - pos.shape[1]))])
    pos = pos - pos.mean(axis=0)
    _, R = np.linalg.eigh(pos.T @ pos)
    frames = [("", np.eye(3)), ("principal ", R[:, ::-1])]     # coordinate axes first: their names win ties
    best = []
    for fname, R in frames:
        p = pos @ R
        found = []
        for name, s in _ELEMENTS:
            perm = _site_permutation(p, p * np.array(s, float), tol)
            if perm is None or np.all(perm == np.arange(len(p))):
                continue
            P = perm_matrix(perm)
            if np.allclose(P @ K @ P.T, K) and np.allclose(P @ V @ P.T, V):
                found.append((fname + name, perm))
        gens, group = [], {tuple(range(len(p)))}
        for name, perm in found:
            if tuple(perm) in group:
                continue
            gens.append((name, perm))
            group |= {tuple(np.asarray(g)[perm]) for g in group}
        if len(gens) > len(best):
            best = gens
    return best


def window_rep(Vw, perm, tol=1e-8):
    """R with P Vw = Vw R (the image of window orbital a is sum_b R[b, a] v_b); raises if the window is not closed"""
    PV = perm_matrix(perm) @ Vw
    R = np.conj(Vw).T @ PV
    if np.max(np.abs(Vw @ R - PV)) > tol:
        raise ValueError("the window is not closed under a symmetry operation of the lattice")
    R[np.abs(R) < tol] = 0
    return R


def _levels(eps, deg_tol):
    """window indices grouped into degenerate levels of eps, in increasing energy"""
    order = np.argsort(eps, kind="stable")
    levels, cur = [], [int(order[0])]
    for a in order[1:]:
        if abs(eps[a] - eps[cur[-1]]) <= deg_tol * max(1.0, abs(eps[a])):
            cur.append(int(a))
        else:
            levels.append(cur)
            cur = [int(a)]
    levels.append(cur)
    return levels


# --- translations (momentum) of a symmetry file ---------------------------------------------------------------------

def load_symmetry(path, K, V):
    """translations [(name, perm, order)] and involutions [(name, perm)] of a ppp_tube.py symmetry file
    (translation_a1, translation_a2 with attrs order; C2prime); raises if one does not leave K and V invariant"""
    with h5py.File(path, "r") as f:
        trans = [(n[len("translation_"):], f[n][()].astype(int), int(f[n].attrs["order"]))
                 for n in ("translation_a1", "translation_a2") if n in f]
        invol = [("C2'", f["C2prime"][()].astype(int))] if "C2prime" in f else []
    for name, perm in [(t[0], t[1]) for t in trans] + invol:
        P = perm_matrix(perm)
        if not (np.allclose(P @ K @ P.T, K) and np.allclose(P @ V @ P.T, V)):
            raise SystemExit(f"{path}: {name} does not leave the hopping and the interaction of the yml invariant")
    return trans, invol


def momentum_window(Vw, eps, trans, deg_tol=1e-8):
    """U (unitary, block-diagonal in the degenerate levels of eps) such that every translation acts diagonally on the
    orbitals of Vw @ U, and j (n_translations, m): orbital a has the eigenvalue e^{2 pi i j[g, a] / order_g} under
    translation g (c^+_a -> e^{2 pi i j / order} c^+_a). Commuting unitaries: the eigenvectors of a generic Hermitian
    combination of them (and their adjoints) are common eigenvectors."""
    m = Vw.shape[1]
    reps = [window_rep(Vw, perm) for _, perm, _ in trans]
    U = np.eye(m, dtype=complex)
    coef = [(np.sqrt(2.0), np.sqrt(3.0)), (np.sqrt(5.0), np.sqrt(7.0))]
    for lv in _levels(eps, deg_tol):
        if len(lv) == 1:
            continue
        M = np.zeros((len(lv), len(lv)), complex)
        for (a, b), R in zip(coef, reps):
            r = R[np.ix_(lv, lv)]
            M += a * (r + np.conj(r).T) + 1j * b * (r - np.conj(r).T)
        U[np.ix_(lv, lv)] = np.linalg.eigh(M)[1]
    j = np.zeros((len(trans), m), int)
    for g, ((name, _, order), R) in enumerate(zip(trans, reps)):
        d = np.diag(np.conj(U).T @ R @ U)
        if np.max(np.abs(np.conj(U).T @ R @ U - np.diag(d))) > 1e-8:
            raise ValueError(f"translation {name} is not diagonal in the adapted window")
        j[g] = np.round(np.angle(d) * order / (2 * np.pi)).astype(int) % order
        if np.max(np.abs(d - np.exp(2j * np.pi * j[g] / order))) > 1e-8:
            raise ValueError(f"translation {name}: eigenvalues are not {order}-th roots of unity")
    return U, j


def momentum_of(op, j, orders):
    """momentum indices (one per translation) of an Operator on momentum orbitals: sum over creators of j minus sum
    over annihilators, modulo the orders; raises if its terms differ"""
    ks = {tuple(int(sum((1 if d else -1) * j[g, a] for d, _, a in f) % o) for g, o in enumerate(orders))
          for _, f in op.terms}
    if len(ks) != 1:
        raise ValueError("terms of an operator carry different momenta")
    return ks.pop()


def adapted_window(Vw, eps, pos, K, V, deg_tol=1e-8, sym_tol=1e-6):
    """U (orthogonal, block-diagonal in the degenerate levels of eps) such that the orbitals of Vw @ U have definite
    parities under every generator, and C maps an empty level onto its occupied partner orbital by orbital.

    Within a degenerate level the measured eigenvectors are arbitrary mixtures, so every symmetry image of a k-field
    operator has up to d^k terms (d the degeneracy) and the projections of build_channels grow with every generator.
    In the adapted basis the images are single terms. U is the identity when no level of the window is degenerate
    (or the window is complex): then nothing changes."""
    m = Vw.shape[1]
    U = np.eye(m)
    if np.iscomplexobj(Vw) and np.max(np.abs(np.imag(Vw))) > 1e-12:
        return U
    Vw = np.real(Vw)
    levels = _levels(eps, deg_tol)
    if all(len(lv) == 1 for lv in levels):
        return U
    reps = [window_rep(Vw, perm) for _, perm in symmetry_generators(pos, K, V, sym_tol)]
    sub = r1.sublattice(K)
    P = None
    if sub is not None:
        try:
            P = np.real(wn.window_ph_matrix(Vw, sub))
        except ValueError:
            P = None
    coef = np.sqrt([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0][:len(reps)])   # distinct sums for distinct sign patterns
    tol = 1e-8
    done = set()
    for lv in sorted(levels, key=lambda lv: -eps[lv[0]]):                  # empty levels first
        if len(lv) == 1 or tuple(lv) in done:
            continue
        e = eps[lv[0]]
        partner = None
        if P is not None and abs(e) > tol:
            partner = next((q for q in levels if len(q) == len(lv) and abs(eps[q[0]] + e) <= tol), None)
        if e < -tol and partner is not None and tuple(partner) in done:
            continue                                                          # set with its empty partner
        M = sum(c * R[np.ix_(lv, lv)] for c, R in zip(coef, reps)) if reps else np.zeros((len(lv), len(lv)))
        _, u = np.linalg.eigh(0.5 * (M + M.T))
        U[np.ix_(lv, lv)] = u
        done.add(tuple(lv))
        if partner is not None and e > tol:
            # s * (empty orbital k) = sum_b (P^T U)[b, k] v_b lies in the partner level: its orbital k
            U[np.ix_(partner, partner)] = P[np.ix_(lv, partner)].T @ u
            done.add(tuple(partner))
    for R in reps:
        Ra = U.T @ R @ U
        if np.max(np.abs(Ra - np.diag(np.diag(Ra)))) > 1e-8:
            print("note: the degenerate levels could not be symmetry-adapted; using the measured window as it is")
            return np.eye(m)
    return U


def in_measured_basis(channels, U):
    """the operators of channels built on the window Vw @ U, rewritten in the orbitals of Vw"""
    out = {}
    for name, ch in channels.items():
        out[name] = dict(ch, items=[(lab, transform(op, U), twoS) for lab, op, twoS in ch["items"]])
    return out


def transform(op, R):
    """image of an Operator under the orbital map c^+_a -> sum_b R[b, a] c^+_b, c_a -> sum_b conj(R[b, a]) c_b"""
    result = wn.Operator()
    for c, f in op.terms:
        term = wn.Operator([(c, ())])
        for d, s, a in f:
            img = wn.Operator([((R[b, a] if d else np.conj(R[b, a])), ((d, s, b),))
                               for b in range(R.shape[0]) if R[b, a] != 0])
            term = term @ img
        result = result + term
    return result


# --- normal order (linear independence) ----------------------------------------------------------------------------------

def _key(f):
    d, s, a = f
    return (1 - d, s, a)                       # creators first, then annihilators; by spin, then orbital


def normal_order(op):
    """{canonical fields: coefficient}: creators (by spin, orbital) left of annihilators, anticommutators expanded"""
    out = {}

    def rec(fields, c):
        for i in range(len(fields) - 1):
            f, g = fields[i], fields[i + 1]
            kf, kg = _key(f), _key(g)
            if kf == kg:
                return                           # c c = 0
            if kf > kg:
                rec(fields[:i] + (g, f) + fields[i + 2:], -c)
                if f[1:] == g[1:]:               # {c, c^+} = 1
                    rec(fields[:i] + fields[i + 2:], c)
                return
        out[fields] = out.get(fields, 0) + c

    for c, f in op.terms:
        rec(tuple(f), c)
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def _norm(no):
    return float(np.sqrt(sum(abs(v) ** 2 for v in no.values())))


# --- candidates ------------------------------------------------------------------------------------------------------------

def _fmt_spin(S):
    S = Fraction(S)
    return str(S.numerator) if S.denominator == 1 else f"{S.numerator}/{S.denominator}"


def candidates(eps, families, spins, tol=1e-8):
    """[(label, Operator O^+ (component M = S), twoS, energy, family)]"""
    occ = [a for a in range(len(eps)) if eps[a] < tol]
    emp = [a for a in range(len(eps)) if eps[a] > -tol]
    out = []
    if "exciton" in families:
        for S in (0, 1):
            if S not in spins:
                continue
            for c, v in itertools.product(emp, occ):
                if c != v:
                    out.append((f"X{S}({c},{v})", wn.exciton(c, v, S)[Fraction(S)], 2 * S, eps[c] - eps[v], "exciton"))
    if "tt" in families:
        tex = [(c, v) for c, v in itertools.product(emp, occ) if c != v]
        for (i, x1), (j, x2) in itertools.combinations_with_replacement(list(enumerate(tex)), 2):
            for S in (0, 1, 2):
                if S not in spins:
                    continue
                op = wn.triplet_pair(x1[0], x1[1], x2[0], x2[1], S)[Fraction(S)]
                if len(op):
                    out.append((f"TT{S}({x1[0]},{x1[1]};{x2[0]},{x2[1]})", op, 2 * S,
                                eps[x1[0]] - eps[x1[1]] + eps[x2[0]] - eps[x2[1]], "tt"))
    for fam, sign, extras in (("trion+", -1, occ), ("trion-", 1, emp)):
        if fam not in families:
            continue
        for Sx in (0, 1):
            for c, v, e in itertools.product(emp, occ, extras):
                if c == v:
                    continue
                op = wn.trion(c, v, e, HALF, Sx, sign)[HALF]
                if len(op):
                    out.append((f"T{fam[-1]}{Sx}({c},{v};{e})", op, 1, eps[c] - eps[v] + sign * eps[e], fam))
    if "particle" in families:
        for a in emp:
            out.append((f"p({a})", wn.creator_spinor(a)[HALF], 1, eps[a], "particle"))
    if "hole" in families:
        for a in occ:
            out.append((f"h({a})", wn.annihilator_spinor(a)[HALF], 1, -eps[a], "hole"))
    return out


def _project(op, maps, signs):
    """prod_k (1 + s_k g_k)/2 applied to op; maps are functions Operator -> Operator"""
    for g, s in zip(maps, signs):
        op = 0.5 * (op + s * g(op))
    return op


def build_channels(Vw, eps, pos, K, V, families=("exciton", "tt"), spins=(0, 1, 2), nmax=8, emax=None,
                   rel_tol=1e-6, sym_tol=1e-6, symmetry=None):
    """{name: dict(items=[(label, Operator, twoS)], energies, parities, C, vacuum, families, momentum)}, generator
    names. symmetry: (translations, involutions) of load_symmetry instead of the point group of the positions, with Vw
    momentum-adapted (momentum_window); the involutions label only channels whose momentum is its own negative."""
    trans = []
    if symmetry is None:
        gens = symmetry_generators(pos, K, V, sym_tol)
    else:
        trans, gens = symmetry
    orders = [o for _, _, o in trans]
    jorb = (np.array([np.round(np.angle(np.diag(window_rep(Vw, perm))) * o / (2 * np.pi)).astype(int) % o
                      for _, perm, o in trans]) if trans else None)
    reps = [window_rep(Vw, perm) for _, perm in gens]
    maps = [lambda o, R=R: transform(o, R) for R in reps]
    sub = r1.sublattice(K)
    P_ph = None
    if sub is not None:
        try:
            P_ph = wn.window_ph_matrix(Vw, sub)
        except ValueError:
            P_ph = None
    chars = list(itertools.product((1, -1), repeat=len(gens)))
    pending = {}
    for label, op, twoS, energy, fam in candidates(eps, families, spins):
        if emax is not None and energy > emax + 1e-12:
            continue
        q = op.charge()
        cvals = (1, -1) if (q == 0 and P_ph is not None) else (0,)
        kmom = momentum_of(op, jorb, orders) if trans else ()
        selfconj = all((2 * k) % o == 0 for k, o in zip(kmom, orders))
        for ch in (chars if selfconj else [()]):          # an involution maps k to -k: a label only if k = -k
            o1 = _project(op, maps, ch)
            if not len(o1):
                continue
            for cval in cvals:
                o2 = o1 if cval == 0 else _project(o1, [lambda o: wn.charge_conjugate(o, P_ph)], [cval])
                no = normal_order(o2)
                nrm = _norm(no)
                if nrm < 1e-10:
                    continue
                if trans and momentum_of(wn.Operator([(1.0, f) for f in no]), jorb, orders) != kmom:
                    raise ValueError(f"{label}: the projections changed the momentum")
                key = (q, twoS, op.sz2(), kmom, ch, cval)
                pending.setdefault(key, []).append((energy, label, (1.0 / nrm) * o2, no, nrm, fam))
    channels = {}
    for key in sorted(pending, key=lambda k: (k[0], k[1], k[2], k[3], k[4], -k[5])):
        q, twoS, twoM, kmom, ch, cval = key
        kept, basis = [], []
        for energy, label, op, no, nrm, fam in sorted(pending[key], key=lambda x: (x[0], x[1])):
            if len(kept) >= nmax:
                break
            vec = {k: v / nrm for k, v in no.items()}
            for b in basis:                                    # Gram-Schmidt residual
                ov = sum(np.conj(b.get(k, 0)) * v for k, v in vec.items())
                vec = {k: vec.get(k, 0) - ov * b.get(k, 0) for k in set(vec) | set(b)}
            r = _norm(vec)
            if r < rel_tol:
                continue
            basis.append({k: v / r for k, v in vec.items()})
            kept.append((energy, label, op, fam))
        if not kept:
            continue
        par = "".join("+" if s > 0 else "-" for s in ch)
        cstr = {1: "_C+", -1: "_C-", 0: ""}[cval]
        name = (f"q{q}_2S{twoS}_2M{twoM}" + (f"_k{'.'.join(map(str, kmom))}" if trans else "")
                + (f"_p{par}" if gens and ch else "") + cstr)
        channels[name] = dict(items=[(lab, op, twoS) for _, lab, op, _ in kept],
                              energies=np.array([e for e, _, _, _ in kept]), parities=par, C=cval,
                              vacuum=int(q == 0 and twoS == 0 and all(s > 0 for s in ch) and cval == 1
                                         and not any(kmom)),
                              families=[f for _, _, _, f in kept], momentum=np.array(kmom, int))
    return channels, [name for name, _ in gens]


def null_test_sectors(channels, n_each=2):
    """sectors with the lowest C = - excitons and C = + triplet pairs of the same (q = 0, S = 0) parity class"""
    out = {}
    for name, ch in channels.items():
        if ch["C"] != -1 or not name.startswith("q0_2S0_"):
            continue
        plus = channels.get(name[:-3] + "_C+")
        if plus is None:
            continue
        xs = [i for i, f in enumerate(ch["families"]) if f == "exciton"][:n_each]
        tts = [i for i, f in enumerate(plus["families"]) if f == "tt"][:n_each]
        if not xs or not tts:
            continue
        out["null_" + ch["parities"]] = dict(
            items=[ch["items"][i] for i in xs] + [plus["items"][i] for i in tts],
            energies=np.concatenate([ch["energies"][xs], plus["energies"][tts]]), parities=ch["parities"], C=0,
            vacuum=0, families=[ch["families"][i] for i in xs] + [plus["families"][i] for i in tts],
            blocks=np.array([len(xs), len(tts)]))
    return out


def write(path, channels, generators, Vw, U=None, translations=None):
    wn.save_operator_set(path, {k: v["items"] for k, v in channels.items()}, Vw.shape[1], Vw)
    with h5py.File(path, "a") as f:
        f.attrs["generators"] = np.array(generators or ["none"], dtype=h5py.string_dtype())
        if translations:
            f.attrs["translations"] = np.array([n for n, _, _ in translations], dtype=h5py.string_dtype())
            f.attrs["translation_orders"] = np.array([o for _, _, o in translations], int)
        if U is not None:
            f["adapted_basis"] = U          # window/eigenvectors = (measured window) @ U (adapted/momentum_window)
        for k, v in channels.items():
            g = f[f"sectors/{k}"]
            g.attrs["parities"], g.attrs["C"], g.attrs["vacuum"] = v["parities"], int(v["C"]), int(v["vacuum"])
            if translations and "momentum" in v:
                g.attrs["momentum"] = v["momentum"]
            g["families"] = np.array(v["families"], dtype=h5py.string_dtype())
            g["energies"] = np.asarray(v["energies"], float)
            if "blocks" in v:
                g["blocks"] = v["blocks"]


def lattice_of(yml):
    sysyml = yml["system"]
    K = ppp_ed.hopping_matrix(sysyml)
    V = r1.interaction(yml, len(K))
    return K, V, np.array(sysyml["positions"], float)


def measured_window(h5, name):
    with h5py.File(h5, "r") as f:
        g = f[f"{name}/Meta/propagator/eigenbasis"]
        return r1.read_tensor(g["eigenvectors"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("yml")
    p.add_argument("--h5", help="ensemble file with the measured window (default: fileIO: h5file of the yml)")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--families", nargs="+", default=["exciton", "tt"],
                   choices=["exciton", "tt", "particle", "hole", "trion+", "trion-"])
    p.add_argument("--spins", nargs="+", type=int, default=[0, 1, 2], help="total spins of the neutral families")
    p.add_argument("--symmetry", help="ppp_tube.py symmetry file: momentum channels of its translations and the "
                                      "C2' parity at self-conjugate momenta, instead of the point group of the positions")
    p.add_argument("--nmax", type=int, default=8, help="operators per channel")
    p.add_argument("--emax", type=float, default=None, help="largest non-interacting energy of a candidate")
    p.add_argument("--channels", nargs="+", default=None, help="keep only these channel names")
    p.add_argument("--null-test", action="store_true")
    args = p.parse_args(argv)

    with open(args.yml) as fh:
        yml = yaml.safe_load(fh)
    if float(yml["system"].get("mu", 0.0)) != 0.0:
        print("note: mu != 0: no C labels (C is a symmetry only at mu = 0)")
    K, V, pos = lattice_of(yml)
    Vw = measured_window(args.h5 or yml["fileIO"]["h5file"], yml["system"]["name"])
    lam = np.real(np.einsum("xa,xy,ya->a", np.conj(Vw), K, Vw))
    eps = -(lam + float(yml["system"].get("mu", 0.0)))
    symmetry = load_symmetry(args.symmetry, K, V) if args.symmetry else None
    U = momentum_window(Vw, eps, symmetry[0])[0] if symmetry else adapted_window(Vw, eps, pos, K, V)
    adapted = not np.array_equal(U, np.eye(len(U)))
    channels, gens = build_channels(Vw @ U if adapted else Vw, eps, pos, K, V, args.families, args.spins, args.nmax,
                                    args.emax, symmetry=symmetry)
    if float(yml["system"].get("mu", 0.0)) != 0.0:
        channels = {k: v for k, v in channels.items() if v["C"] == 0}
    if args.null_test:
        channels.update(null_test_sectors(channels))
    if args.channels:
        channels = {k: v for k, v in channels.items() if k in args.channels}
    write(args.output, channels, gens, Vw @ U if adapted else Vw, U if adapted else None,
          symmetry[0] if symmetry else None)
    tr = f"translations: {', '.join(f'{n} (order {o})' for n, _, o in symmetry[0])}; " if symmetry else ""
    print(f"{tr}generators: {', '.join(gens) or 'none'}; window of {Vw.shape[1]} orbitals, eps = {np.round(eps, 4)}"
          + ("; degenerate levels symmetry-adapted (labels refer to the adapted orbitals)" if adapted else ""))
    for k, v in channels.items():
        print(f"  {k:28s} {len(v['items']):2d} operators  E0 = {', '.join(f'{e:.3f}' for e in v['energies'])}"
              + ("  (vacuum channel)" if v["vacuum"] else ""))
    print(f"wrote {args.output}: {len(channels)} sectors")
    return 0


if __name__ == "__main__":
    sys.exit(main())

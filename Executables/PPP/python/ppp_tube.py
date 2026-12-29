#!/usr/bin/env python3
"""Periodic (n,m) carbon nanotubes: NSL yml inputs and a symmetry file for PPP simulations.

    python ppp_tube.py 7 5 --dielectric 2 --beta 24 --Nt 96 -o tube_7-5.yml   # 1 translational cell, 436 sites
    python ppp_tube.py 7 5 --cells 3 ... -o tube_7-5_c3.yml                    # 3 cells, 1308 sites
    python ppp_tube.py 7 5 --torus 3 1 -o tube_7-5_T3_1.yml                    # 16-site twisted torus (for ED)
    python ppp_tube.py 7 5 --cells 2 --potential V.json ... -o tube.yml        # any V(r) instead of the Ohno form

Geometry: ideal rolled graphene (no curvature relaxation), bond length a_CC (--acc, 1.42 Angstrom), lattice constant
a = sqrt(3) a_CC, a1 = a (sqrt3/2, 1/2), a2 = a (sqrt3/2, -1/2), sites A at 0 and B at (a1 + a2)/3. Chiral vector
C = n a1 + m a2, N = n^2 + nm + m^2, dR = gcd(2n+m, 2m+n), translational vector T = t1 a1 + t2 a2 with
t1 = (2m+n)/dR, t2 = -(2n+m)/dR.

Default torus: spanned by C and Nc T (--cells Nc); the sites are the honeycomb sites in the half-open parallelogram,
Nx = 4 N Nc / dR. The sheet is rolled onto the cylinder of radius R = |C|/(2 pi): theta = 2 pi (r.C)/|C|^2,
z = r.z_hat (z_hat the in-plane unit vector perpendicular to C, along T), position (R cos theta, R sin theta, z) in
units of a_CC (`PPP: length unit`). The periodic copies are axial translations by L = Nc |T|, written as
`PPP: periodic: [[0, 0, L/a_CC]]`: NSL takes the minimum image along this vector with 3D (chord) distances, so the
distance-based forms (ohno, mataga-nishimoto) stay valid.

--torus p q: the torus spanned by C and T' = p a1 + q a2 instead (small twisted tori, e.g. for exact diagonalization).
Its periodic copies are screw images (rotation about the axis plus an axial shift), so V is computed here (the distance
to the nearest periodic image, 3D chord distances) and written with `form: explicit`.

--potential FILE: V(r) = u0 [r = 0] + sum_j c_j / sqrt(r^2 + a_j^2) + sum_k g_k exp(-r^2 / 2 s_k^2) in eV, r in Angstrom, from a
json file {"onsite": u0, "coulomb": [[c, a], ...], "gaussians": [[g, s], ...]} instead of --form, --U and --dielectric. V is
computed here at the same distances and written with `form: explicit` (Nx^2 numbers: 15 MB for 872 sites). With strengths
>= 0 every term has a positive Fourier transform; the minimum image can still spoil that, so V is checked as always.

Bonds: the 3 nearest neighbours of the unrolled sheet modulo the torus (integer lattice-index arithmetic, no distance
search); every site must have 3 distinct neighbours, so tori whose lattice contains a neighbour difference are rejected
(e.g. one cell of an armchair tube, |T| = a: use --cells 2 or more). Uniform hopping 1. Energies are in units of kappa
(the hopping energy, --hopping-energy in eV; the hopping is never called t); --U is in eV.

Symmetry file `<yml stem>_symmetry.h5` (--no-symmetry to skip): site permutations of the sheet translations by a1 and
a2 (screw operations of the tube) and of a twofold axis perpendicular to the tube (C2'), sublattice, unrolled
coordinates, lattice indices and the Bloch states of the hopping matrix from zone folding; layout in write_symmetry.

Self-checks on every run (summary on stderr, any failure raises): site count, 3 distinct neighbours, bipartite;
translations and C2' commute with the hopping matrix and with V (as NSL builds it) to 1e-12; eigvalsh of the hopping
matrix equals the zone-folding spectrum to 1e-10; the Bloch vectors are orthonormal eigenvectors of the hopping matrix
and of both translations to 1e-10; V is positive definite.
"""

import argparse
import json
import math
import os
import sys
from math import gcd

import numpy as np

from ppp_ed import min_image_distances  # the minimum image of NSL::PPP (`PPP: periodic`)

E2 = 14.399645                          # e^2/(4 pi eps0) in eV Angstrom (NSL::PPP::e2_eV_Angstrom)
FORMS = ("ohno", "mataga-nishimoto", "onsite")
VALLEYS = {+1: (2 * math.pi / 3, -2 * math.pi / 3), -1: (-2 * math.pi / 3, 2 * math.pi / 3)}   # (k.a1, k.a2) of K, K'
SYM_TOL, SPEC_TOL = 1e-12, 1e-10


def egcd(a, b):
    """(g, x, y) with a x + b y = g = gcd(a, b) >= 0"""
    x0, y0, x1, y1, r0, r1 = 1, 0, 0, 1, abs(a), abs(b)
    while r1:
        k = r0 // r1
        r0, r1, x0, x1, y0, y1 = r1, r0 - k * r1, x1, x0 - k * x1, y1, y0 - k * y1
    return r0, x0 * (1 if a >= 0 else -1), y0 * (1 if b >= 0 else -1)


def lattice_vector(p, q):
    """'p a1 + q a2' with the sign of q written out"""
    return f"{p} a1 {'-' if q < 0 else '+'} {abs(q)} a2"


def f_bloch(phases):
    """f(k) = 1 + e^{-i k.a1} + e^{-i k.a2}: the A-B block of the hopping matrix for Bloch sums over cells"""
    phases = np.asarray(phases, float)
    return 1 + np.exp(-1j * phases[..., 0]) + np.exp(-1j * phases[..., 1])


def offdiagonal(r_lu, U, hopping_energy, length_unit, dielectric, form, e2=E2):
    """NSL::PPP::offDiagonal: V(r) in units of kappa for U in units of kappa and r in length units"""
    x = U * hopping_energy * dielectric * length_unit * np.asarray(r_lu) / e2
    if form == "ohno":
        return U / np.sqrt(1 + x * x)
    if form == "mataga-nishimoto":
        return U / (1 + x)
    if form == "onsite":
        return np.zeros_like(x)
    raise ValueError(f"unknown form {form!r} (expected one of {', '.join(FORMS)})")


def read_potential(path):
    """(V, text): V(r) in eV for r in Angstrom and its formula, from the json file of --potential"""
    with open(path) as f:
        d = json.load(f)
    unknown = set(d) - {"onsite", "coulomb", "gaussians", "comment"}
    if unknown:
        raise SystemExit(f"{path}: unknown entries {sorted(unknown)} (onsite, coulomb, gaussians, comment)")
    u0, coulomb, gauss = float(d.get("onsite", 0)), d.get("coulomb", []), d.get("gaussians", [])

    def V(r):
        r2 = np.asarray(r, float) ** 2
        return (u0 * (r2 < 1e-12) + sum(c / np.sqrt(r2 + a * a) for c, a in coulomb)
                + sum(g * np.exp(-r2 / (2 * s * s)) for g, s in gauss))
    text = " + ".join([f"{u0:.10g} [r = 0]"] + [f"{c:.10g}/sqrt(r^2 + {a:.10g}^2)" for c, a in coulomb]
                      + [f"{g:.10g} exp(-r^2/(2 {s:.10g}^2))" for g, s in gauss])
    return V, text


def nsl_interaction(pos_lu, periodic_lu, U, hopping_energy, length_unit, dielectric, form):
    """The V (units of kappa) that NSL builds from `system: positions` and the PPP block; V_xx = U"""
    r = min_image_distances(pos_lu, periodic_lu) if periodic_lu else min_image_distances(pos_lu, [])
    V = offdiagonal(r, U, hopping_energy, length_unit, dielectric, form)
    np.fill_diagonal(V, U)
    return V


def is_bipartite(n, bonds):
    colour = -np.ones(n, int)
    adj = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    for start in range(n):
        if colour[start] >= 0:
            continue
        colour[start] = 0
        stack = [start]
        while stack:
            i = stack.pop()
            for j in adj[i]:
                if colour[j] < 0:
                    colour[j] = 1 - colour[i]
                    stack.append(j)
                elif colour[j] == colour[i]:
                    return False
    return True


def infinite_tube_gap(n, m, samples=2001):
    """free-electron gap (units of kappa) of the infinite (n,m) tube from its cutting lines k = mu K1 + s K2"""
    N, dR = n * n + n * m + m * m, gcd(2 * n + m, 2 * m + n)
    Nh, t1, t2 = 2 * N // dR, (2 * m + n) // dR, -(2 * n + m) // dR
    x = 2 * np.pi * np.array([-t2, t1]) / Nh               # (K1.a1, K1.a2): K1.C = 2 pi, K1.T = 0
    y = 2 * np.pi * np.array([m, -n]) / Nh                 # K2: K2.C = 0, K2.T = 2 pi
    mu = np.arange(Nh)[:, None, None]
    s = np.linspace(-0.5, 0.5, samples)[None, :, None]
    absf = np.abs(f_bloch(mu * x + s * y))
    imu, js = np.unravel_index(np.argmin(absf), absf.shape)
    g = lambda t: abs(f_bloch(imu * x + t * y))           # noqa: E731  (every s on a cutting line is allowed)
    lo, hi = s[0, js, 0] - 1.0 / (samples - 1), s[0, js, 0] + 1.0 / (samples - 1)
    r = (math.sqrt(5) - 1) / 2
    for _ in range(100):                                    # golden section
        a, b = hi - r * (hi - lo), lo + r * (hi - lo)
        if g(a) < g(b):
            hi = b
        else:
            lo = a
    return 2 * min(g(0.5 * (lo + hi)), absf.min())


class Tube:
    """(n,m) nanotube as a honeycomb torus spanned by C and T' (default T' = cells T), rolled onto a cylinder.

    Sites are labelled by lattice indices (i, j, b): planar position i a1 + j a2 + b (a1 + a2)/3, with (i, j) reduced
    into the half-open parallelogram [0,1) C + [0,1) T' by exact integer arithmetic. Site order: by axial position,
    then by angle, then sublattice (A before B).
    """

    def __init__(self, n, m, cells=1, torus=None, acc=1.42):
        n, m = int(n), int(m)
        if n < 0 or m < 0 or n + m == 0:
            raise ValueError(f"chirality ({n},{m}): need n, m >= 0, not both 0")
        self.n, self.m, self.acc = n, m, float(acc)
        self.N = n * n + n * m + m * m
        self.dR = gcd(2 * n + m, 2 * m + n)
        self.t1, self.t2 = (2 * m + n) // self.dR, -(2 * n + m) // self.dR
        if torus is None:
            if int(cells) < 1:
                raise ValueError("--cells must be >= 1")
            self.cells, self.twisted = int(cells), False
            self.p, self.q = self.cells * self.t1, self.cells * self.t2
        else:
            self.cells, self.twisted = None, True
            self.p, self.q = int(torus[0]), int(torus[1])
        self.D = n * self.q - m * self.p
        if self.D == 0:
            raise ValueError(f"T' = ({self.p}, {self.q}) is parallel to C = ({n}, {m})")
        self.Ncell = abs(self.D)
        self.Nx = 2 * self.Ncell

        a = math.sqrt(3) * self.acc
        self.a1 = a * np.array([math.sqrt(3) / 2, 0.5])
        self.a2 = a * np.array([math.sqrt(3) / 2, -0.5])
        self.basis = (self.a1 + self.a2) / 3
        self.C = n * self.a1 + m * self.a2
        self.Tp = self.p * self.a1 + self.q * self.a2
        self.circumference = float(np.linalg.norm(self.C))
        self.R = self.circumference / (2 * math.pi)
        zhat = np.array([-self.C[1], self.C[0]]) / self.circumference
        self.zhat = zhat if self.Tp @ zhat > 0 else -zhat
        self.L = float(self.Tp @ self.zhat)                 # axial period (Angstrom)
        # rotation per period: 2 pi (T'.C)/|C|^2, exact: 2 T'.C/a^2 = 2pn + 2qm + pm + qn (0 for the default torus)
        self.twist = 2 * math.pi * (2 * self.p * n + 2 * self.q * m + self.p * m + self.q * n) / (2 * self.N)
        self._enumerate()
        self._neighbours()

    # ---------------------------------------------------------------- lattice
    def _canonical(self, i, j, b):
        """(i, j) reduced into the parallelogram, and the exact fractional coordinates u, w (units of 1/(3|D|))"""
        n, m, p, q = self.n, self.m, self.p, self.q
        s, A = (1 if self.D > 0 else -1), 3 * self.Ncell
        x, y = 3 * np.asarray(i) + b, 3 * np.asarray(j) + b
        u, w = s * (x * q - y * p), s * (n * y - m * x)    # r = (u C + w T') / (3|D|)
        ku, kw = np.floor_divide(u, A), np.floor_divide(w, A)
        return i - ku * n - kw * p, j - ku * m - kw * q, u - ku * A, w - kw * A

    def _enumerate(self):
        n, m, p, q = self.n, self.m, self.p, self.q
        cx, cy = (0, n, p, n + p), (0, m, q, m + q)
        self._i0, self._j0 = min(cx) - 1, min(cy) - 1
        I, J = np.meshgrid(np.arange(self._i0, max(cx) + 2), np.arange(self._j0, max(cy) + 2), indexing="ij")
        I, J = I.ravel(), J.ravel()
        rows = []
        for b in (0, 1):
            i2, j2, u, w = self._canonical(I, J, b)
            keep = (i2 == I) & (j2 == J)
            rows.append(np.stack([I[keep], J[keep], np.full(keep.sum(), b), u[keep], w[keep]], 1))
        rows = np.concatenate(rows)
        if len(rows) != self.Nx:
            raise RuntimeError(f"found {len(rows)} sites in the torus cell, expected 2|D| = {self.Nx}")
        rows = rows[np.lexsort((rows[:, 2], rows[:, 3], rows[:, 4]))]   # by axial coordinate w, angle u, sublattice
        self.index = rows[:, :3].astype(np.int64)                        # (i, j, b)
        self.sublattice = self.index[:, 2].copy()
        self._lookup = -np.ones((max(cx) - self._i0 + 2, max(cy) - self._j0 + 2, 2), np.int64)
        self._lookup[self.index[:, 0] - self._i0, self.index[:, 1] - self._j0, self.index[:, 2]] = np.arange(self.Nx)
        i, j, b = self.index.T
        self.unrolled = i[:, None] * self.a1 + j[:, None] * self.a2 + b[:, None] * self.basis   # Angstrom
        num = (3 * i + b) * (2 * n + m) + (3 * j + b) * (2 * m + n)    # 6N (r.C)/|C|^2, exact
        self.theta = 2 * math.pi * np.mod(num, 6 * self.N) / (6 * self.N)
        self.z = self.unrolled @ self.zhat
        self.positions = np.stack([self.R * np.cos(self.theta), self.R * np.sin(self.theta), self.z], 1)  # Angstrom

    def site(self, i, j, b):
        """site index of lattice indices (i, j, b) (arrays allowed), modulo the torus"""
        i2, j2, _, _ = self._canonical(np.asarray(i), np.asarray(j), b)
        return self._lookup[i2 - self._i0, j2 - self._j0, b]

    def _neighbours(self):
        i, j, b = self.index.T
        nb = np.empty((self.Nx, 3), np.int64)
        A, B = b == 0, b == 1
        # A(i,j) - B(i,j), B(i-1,j), B(i,j-1);  B(i,j) - A(i,j), A(i+1,j), A(i,j+1)
        for c, (di, dj) in enumerate(((0, 0), (-1, 0), (0, -1))):
            nb[A, c] = self.site(i[A] + di, j[A] + dj, 1)
            nb[B, c] = self.site(i[B] - di, j[B] - dj, 0)
        srt = np.sort(nb, axis=1)
        bad = np.nonzero((srt[:, 0] == srt[:, 1]) | (srt[:, 1] == srt[:, 2]))[0]
        if len(bad):
            raise ValueError(f"({self.n},{self.m}) torus T'=({self.p},{self.q}), {self.Nx} sites: site {bad[0]} has "
                             f"fewer than 3 distinct neighbours (the torus is too small / degenerate)")
        self.neighbours = nb
        self.bonds = sorted({(int(min(s, t)), int(max(s, t))) for s in range(self.Nx) for t in nb[s]})
        if len(self.bonds) != 3 * self.Nx // 2:
            raise RuntimeError(f"{len(self.bonds)} bonds, expected 3 Nx/2 = {3 * self.Nx // 2}")

    def hopping_matrix(self):
        K = np.zeros((self.Nx, self.Nx))
        K[np.repeat(np.arange(self.Nx), 3), self.neighbours.ravel()] = 1.0
        return K

    # ---------------------------------------------------------------- symmetries
    def translation(self, di, dj):
        """perm[s] = image of site s under the sheet translation r -> r + di a1 + dj a2 (a screw operation)"""
        i, j, b = self.index.T
        return self.site(i + di, j + dj, b)

    def c2prime(self):
        """r -> -r about the hexagon centre -(a1 + a2)/3: (i, j, b) -> (-i-1, -j-1, 1-b); a C2 axis perpendicular to the
        tube on the cylinder (theta -> -theta, z -> -z up to a shift)"""
        i, j, b = self.index.T
        return self.site(-i - 1, -j - 1, 1 - b)

    def translation_order(self, di, dj):
        """smallest k > 0 with k (di a1 + dj a2) in the torus lattice"""
        # (x, y) is a torus vector iff D | (x q - y p) and D | (n y - m x)
        x, y = di, dj
        return self.Ncell // gcd(self.Ncell, gcd(x * self.q - y * self.p, self.n * y - self.m * x))

    # ---------------------------------------------------------------- interaction
    @property
    def periodic(self):
        """`PPP: periodic` translation vectors (Angstrom); None for a twisted torus (screw images)"""
        return None if self.twisted else [(0.0, 0.0, self.L)]

    def image_distances(self):
        """3D distance (Angstrom) from each site to the nearest periodic image of every other site; for a twisted
        torus the images are the screw images (rotation n*twist, shift n*L) for every n that can be closer"""
        if not self.twisted:
            return min_image_distances(self.positions, self.periodic)
        dth = self.theta[:, None] - self.theta[None, :]
        dz = self.z[:, None] - self.z[None, :]
        nmax = int(math.ceil(math.sqrt(4 * self.R ** 2 + self.L ** 2) / self.L)) + 1
        r2 = np.full(dz.shape, np.inf)
        for k in range(-nmax, nmax + 1):
            r2 = np.minimum(r2, (2 * self.R * np.sin((dth - k * self.twist) / 2)) ** 2 + (dz - k * self.L) ** 2)
        r = np.sqrt(r2)
        return 0.5 * (r + r.T)

    def interaction(self, U_eV, dielectric, hopping_energy, form="ohno", potential=None):
        """V in units of kappa with V_xx = U: as NSL builds it from the yml (default torus), or the explicit matrix
        written for a twisted torus or a potential V(r) of read_potential"""
        if potential is not None:
            V = potential(self.image_distances()) / hopping_energy
            return 0.5 * (V + V.T)
        U = U_eV / hopping_energy
        if not self.twisted:
            return nsl_interaction(self.positions / self.acc, [np.array(v) / self.acc for v in self.periodic],
                                   U, hopping_energy, self.acc, dielectric, form)
        V = offdiagonal(self.image_distances() / self.acc, U, hopping_energy, self.acc, dielectric, form)
        np.fill_diagonal(V, U)
        return V

    # ---------------------------------------------------------------- zone folding
    def kgrid(self):
        """allowed momenta as integer numerators X (Nk, 2): (k.a1, k.a2) = 2 pi X / |D|, with k.C, k.T' in 2 pi Z"""
        n, m, p, q, Dabs = self.n, self.m, self.p, self.q, self.Ncell
        # X runs over the lattice spanned by (q, -p), (-m, n) modulo |D|; Hermite basis (h1, 0), (c, g2)
        g2, al, be = egcd(-p, n)
        c, h1 = al * q - be * m, Dabs // g2
        s, r = np.arange(Dabs // g2)[:, None], np.arange(g2)[None, :]
        X = np.stack([np.mod(s * c + r * h1, Dabs).ravel(), np.mod(s * g2 + 0 * r, Dabs).ravel()], 1)
        if np.any(np.mod(n * X[:, 0] + m * X[:, 1], Dabs)) or np.any(np.mod(p * X[:, 0] + q * X[:, 1], Dabs)):
            raise RuntimeError("k grid: a momentum violates k.C, k.T' in 2 pi Z")
        if len({tuple(x) for x in X}) != Dabs:
            raise RuntimeError("k grid: momenta are not distinct")
        return X

    def momenta(self):
        """(phases (Nk,2) = (k.a1, k.a2) with k folded into the first Brillouin zone, cartesian k (Nk,2) in 1/a_CC)"""
        A = np.array([self.a1, self.a2]) / self.acc            # rows a1, a2 in units of a_CC
        Bm = 2 * np.pi * np.linalg.inv(A).T                     # rows b1, b2
        ph = 2 * np.pi * self.kgrid() / self.Ncell
        ph = ph - 2 * np.pi * np.round(ph / (2 * np.pi))
        k = np.linalg.solve(A, ph.T).T
        shifts = np.array([(l1, l2) for l1 in (-1, 0, 1) for l2 in (-1, 0, 1)])
        cand = k[:, None, :] + (shifts @ Bm)[None, :, :]
        best = np.argmin((cand ** 2).sum(-1), axis=1)
        k = cand[np.arange(len(k)), best]
        return k @ A.T, k

    def free_gap(self):
        """free-electron gap 2 min |f(k)| on this torus (units of kappa)"""
        return 2 * float(np.abs(f_bloch(self.momenta()[0])).min())

    def bloch(self):
        """Bloch states of the hopping matrix K (H = -kappa K). Per k: valence (band 0, eps = -|f|, eigenvalue +|f| of
        K, cell coefficients (1, e^{-i arg f})/sqrt2 on (A, B)) and conduction (band 1, eps = +|f|,
        (1, -e^{-i arg f})/sqrt2); psi[s] = e^{i (k.a1 i_s + k.a2 j_s)} c[b_s] / sqrt(Ncell). Columns ordered by eps
        (ascending, ties by k, band). valley: the closer of K, K' (ties: K)."""
        ph, k = self.momenta()
        f = f_bloch(ph)
        absf = np.abs(f)
        phase = np.where(absf > 1e-12, np.exp(-1j * np.angle(f)), 1.0)
        coef = np.empty((len(ph), 2, 2), complex)
        coef[:, 0, 0], coef[:, 0, 1] = 1 / math.sqrt(2), phase / math.sqrt(2)
        coef[:, 1, 0], coef[:, 1, 1] = 1 / math.sqrt(2), -phase / math.sqrt(2)
        energy = np.stack([-absf, absf], 1)
        A = np.array([self.a1, self.a2]) / self.acc
        Bm = 2 * np.pi * np.linalg.inv(A).T
        shifts = np.array([(l1, l2) for l1 in (-2, -1, 0, 1, 2) for l2 in (-2, -1, 0, 1, 2)]) @ Bm
        dist = {}
        for v, kv in VALLEYS.items():
            Kc = np.linalg.solve(A, np.array(kv))
            dist[v] = np.sqrt(((k[:, None, :] - Kc - shifts[None]) ** 2).sum(-1)).min(1)
        valley = np.where(dist[+1] <= dist[-1], 1, -1)
        kidx = np.repeat(np.arange(len(ph)), 2)
        band = np.tile([0, 1], len(ph))
        eps = energy.ravel()
        order = np.lexsort((band, kidx, np.round(eps, 12)))
        return dict(phases=ph, k=k, energy=energy, valley=valley, valley_distance=np.minimum(dist[+1], dist[-1]),
                    coefficients=coef, column_k=kidx[order], column_band=band[order], column_energy=eps[order])

    def bloch_vectors(self, bl, cols=None):
        """Nx x len(cols) matrix of normalized Bloch vectors (columns as in bl['column_*'])"""
        cols = np.arange(self.Nx) if cols is None else np.asarray(cols)
        kk, bb = bl["column_k"][cols], bl["column_band"][cols]
        i, j, b = self.index.T
        ph = bl["phases"][kk]
        wave = np.exp(1j * (np.outer(i, ph[:, 0]) + np.outer(j, ph[:, 1])))
        return wave * bl["coefficients"][kk[None, :], bb[None, :], b[:, None]] / math.sqrt(self.Ncell)

    def label(self):
        base = f"tube_{self.n}-{self.m}"
        return f"{base}_T{self.p}_{self.q}" if self.twisted else f"{base}_c{self.cells}"

    def description(self):
        if self.twisted:
            return (f"({self.n},{self.m}) carbon nanotube on the twisted torus C, T' = "
                    f"{lattice_vector(self.p, self.q)} (screw period: shift {self.L / 10:.4f} nm, "
                    f"rotation {math.degrees(self.twist):.4f} deg)")
        return (f"({self.n},{self.m}) carbon nanotube, {self.cells} translational cell{'s' * (self.cells > 1)}, "
                "periodic along the axis")


# ==================================================================== checks
def self_check(tube, V, bl, verbose=True, out=None):
    """runs every check, prints a summary (default: stderr) and raises RuntimeError on a failure;
    returns [(name, value, ok)]"""
    out = sys.stderr if out is None else out
    res = []
    add = lambda name, value, ok: res.append((name, value, bool(ok)))   # noqa: E731
    Nx = tube.Nx
    if not tube.twisted:
        expect = 4 * tube.N * tube.cells // tube.dR
        add(f"Nx = 4 N Nc / dR = {expect}", Nx, Nx == expect)
    else:
        expect = 2 * abs(tube.n * tube.q - tube.m * tube.p)
        add(f"Nx = 2 |n q - m p| = {expect}", Nx, Nx == expect)
    add("3 distinct neighbours per site", 3, len(tube.bonds) == 3 * Nx // 2)
    add("bipartite", 1, is_bipartite(Nx, tube.bonds))
    K = tube.hopping_matrix()
    perms = {"a1": tube.translation(1, 0), "a2": tube.translation(0, 1), "C2'": tube.c2prime()}
    for name, P in perms.items():
        ok = np.array_equal(np.sort(P), np.arange(Nx))
        dK = float(np.abs(K[np.ix_(P, P)] - K).max()) if ok else np.inf
        dV = float(np.abs(V[np.ix_(P, P)] - V).max()) if ok else np.inf
        add(f"{name}: permutation, P K P^T = K", dK, ok and dK == 0)
        add(f"{name}: P V P^T = V", dV, ok and dV < SYM_TOL)
    add("C2' involution, swaps sublattices", 0,
        np.array_equal(perms["C2'"][perms["C2'"]], np.arange(Nx))
        and np.all(tube.sublattice[perms["C2'"]] != tube.sublattice))
    lam = np.linalg.eigvalsh(K)
    fold = np.sort(np.concatenate([bl["energy"][:, 0], bl["energy"][:, 1]]))
    add("eigvalsh(K) = zone folding", float(np.abs(lam - fold).max()), np.abs(lam - fold).max() < SPEC_TOL)
    devK = devT = devO = 0.0
    rng = np.random.default_rng(1)
    probe = rng.normal(size=(Nx, 4)) + 1j * rng.normal(size=(Nx, 4))
    W_probe = np.zeros((Nx, 4), complex)
    nb = tube.neighbours
    for s in range(0, Nx, 512):
        cols = np.arange(s, min(s + 512, Nx))
        W = tube.bloch_vectors(bl, cols)
        lamc = -bl["column_energy"][cols]                       # eigenvalue of K
        KW = W[nb[:, 0]] + W[nb[:, 1]] + W[nb[:, 2]]
        devK = max(devK, float(np.abs(KW - W * lamc).max()))
        for c, P in enumerate((perms["a1"], perms["a2"])):
            PW = np.empty_like(W)
            PW[P] = W                                           # (P psi)[perm[s]] = psi[s]
            ev = np.exp(-1j * bl["phases"][bl["column_k"][cols], c])
            devT = max(devT, float(np.abs(PW - W * ev).max()))
        W_probe += W @ (W.conj().T @ probe)
    devO = float(np.abs(W_probe - probe).max() / np.abs(probe).max())
    add("Bloch vectors: K W = W lambda", devK, devK < SPEC_TOL)
    add("Bloch vectors: translations a1, a2 diagonal", devT, devT < SPEC_TOL)
    add("Bloch vectors: W W^+ = 1 (random probes)", devO, devO < SPEC_TOL)
    vmin = float(np.linalg.eigvalsh(V).min())
    add("V positive definite: smallest eigenvalue (kappa)", vmin, vmin > 0)
    add("V symmetric", float(np.abs(V - V.T).max()), np.abs(V - V.T).max() == 0)
    if verbose:
        width = max(len(r[0]) for r in res)
        print(f"ppp_tube self-checks, {tube.description()}, Nx = {Nx}:", file=out)
        for name, value, ok in res:
            print(f"  {name:{width}s}  {value:<10.3g} {'ok' if ok else 'FAIL'}", file=out)
    failed = [r[0] for r in res if not r[2]]
    if failed:
        raise RuntimeError("ppp_tube self-checks failed: " + "; ".join(failed))
    return res


# ==================================================================== output
def _level(name, shift):
    """HOMO-1, LUMO+2, ... (shift 0: the name itself)"""
    return name if shift == 0 else f"{name}{shift:+d}"


def yml_text(tube, args, V, info):
    U = args.U / args.hopping_energy
    acc, Nx = tube.acc, tube.Nx
    explicit = tube.twisted or args.potential
    tag = (os.path.splitext(os.path.basename(args.potential))[0] if args.potential
           else f"{args.form}_eps{args.dielectric:g}")
    source = f"potential {tag}" if args.potential else f"{args.form}, U = {args.U:g} eV, eps = {args.dielectric:g}"
    h5 = args.h5file or f"{tube.label()}_{tag}_b{args.beta:g}_Nt{args.Nt}.h5"
    gb = (2 * args.time_sources + 1) * 2 * args.Nt * Nx * Nx * 16 / 1e9
    lines = [
        f"# {tube.description()}: {Nx} sites, {len(tube.bonds)} bonds, "
        f"bipartite = {'yes' if info['bipartite'] else 'no'}",
        f"# chirality ({tube.n},{tube.m}): N = {tube.N}, dR = {tube.dR}, T = {lattice_vector(tube.t1, tube.t2)}; "
        f"torus spanned by C and T' = {lattice_vector(tube.p, tube.q)} ({tube.Ncell} unit cells)",
        f"# ideal rolled graphene (no curvature relaxation), a_CC = {acc:g} Angstrom = 1 length unit;",
        "# positions (R cos theta, R sin theta, z) with the tube axis along z",
        f"# diameter d = {2 * tube.R / 10:.4f} nm, axial length L = {tube.L / 10:.4f} nm; "
        f"one added carrier: density 1/L = {10 / tube.L:.4f} per nm",
        f"# free-electron gap (zone folding): {info['gap_torus']:.4f} kappa on this torus, "
        f"{info['gap_infinite']:.4f} kappa for the infinite tube",
        f"# smallest eigenvalue of V ({source}): {info['vmin']:.4f} kappa; U/kappa = {U:.6g}",
        f"# energies in units of kappa = {args.hopping_energy:g} eV; hopping is never called t",
    ]
    if args.potential:
        lines.append(f"# V(r) = {info['formula']} eV, r in Angstrom; V(0) = {args.U:.10g} eV")
    if info.get("symmetry"):
        lines.append(f"# symmetry file: {os.path.basename(info['symmetry'])} (translations a1, a2, C2', Bloch states)")
    lines.append("# generated by: python ppp_tube.py " + " ".join(info["argv"]))
    lines += [
        "",
        "system:",
        f"  name: {tube.label()}",
        f"  nions: {Nx}",
        f"  Nt: {args.Nt}",
        f"  beta: {args.beta:g}",
        f"  U: {U:.17g}",
        "  mu: 0",
        "  offset: 0",
        "  positions:",
    ]
    lines += [f"  - [{x:.10f}, {y:.10f}, {z:.10f}]" for x, y, z in tube.positions / acc]
    lines += ["  adjacency:"]
    lines += [f"  - [{i}, {j}]" for i, j in tube.bonds]
    lines += [
        "  hopping: 1                      # every bond (units of kappa)",
        "",
        "PPP:",
    ]
    col = lambda text, comment: text.ljust(24) + "# " + comment   # noqa: E731
    if explicit:
        lines += [
            col("  form: explicit", f"V below: {source} at the distance to the nearest "
                                    f"{'screw' if tube.twisted else 'periodic'} image (3D chord)"),
            col(f"  hopping energy: {args.hopping_energy:g}", "eV"),
            col(f"  length unit: {acc:g}", "Angstrom (a_CC); not used by form explicit"),
            col(f"  dielectric: {1 if args.potential else args.dielectric:g}",
                "not used by form explicit" if args.potential else "already included in V"),
            col("  V:", "units of kappa"),
        ]
        lines += ["  - [" + ", ".join(f"{v:.17g}" for v in row) + "]" for row in V]
    else:
        lines += [
            col(f"  form: {args.form}", "ohno | mataga-nishimoto | onsite | explicit"),
            col(f"  hopping energy: {args.hopping_energy:g}", "eV"),
            col(f"  length unit: {acc:g}", "Angstrom (a_CC, the planar bond length)"),
            f"  dielectric: {args.dielectric:g}",
            f"  periodic: [[0, 0, {tube.L / acc!r}]]   # axial period L/a_CC: minimum image, 3D chord distances",
        ]
    radial = 1.0 / math.sqrt(args.Nt * Nx)
    lines += [
        "",
        "HMC:",
        f"  autotune: {'true' if args.autotune else 'false'}   # true: thermalize, tune Nmd and produce in one run; "
        "false: fixed Leapfrog: Nmd",
        "  start: cold      # cold (phi = 0) or gaussian (sample of the gauge action)",
        (f"  seed: {args.seed}" if args.seed is not None else "  # seed: 1234     # makes the run reproducible"),
        f"  Ntherm: {args.Ntherm}",
        f"  Nconf: {args.Nconf}",
        "  save frequency: 1",
        "  Nradial: 1",
        f"  radial scale: {radial!r}   # 1/sqrt(Nt*Nx) (arXiv:2504.01575)",
        "  Nhmc: 1",
    ]
    if args.bridge:     # same yml lines and defaults as ppp_geometry.py (singlet-fission branch)
        lines += ["  bridge:                       # multi-slice bridge link; the analysis reweights by 1/Lambda",
                  f"    theta: {args.bridge_theta!r}",
                  f"    slice: {args.bridge_slice}"]
    if args.mode_flips:
        lines.append(f"  mode flips: {args.mode_flips}")
    lines += [
        "",
        "Leapfrog:",
        f"  trajectory length: {math.pi / 2!r}   # pi/2, optimal for exact Fourier acceleration",
        "  Fourier acceleration: true   # exact Fourier acceleration (see README)",
        f"  Nmd: {args.Nmd}" + ("            # starting value of the tuning" if args.autotune else ""),
        "",
        "stability: QR",
        "",
        f"force scan: {args.force_scan}".ljust(23)
        + " # HubbardExp force with stability QR: tree (all slices batched) | blocked (lean, for large Nx)",
        (f"force block size: {args.block_size}" if args.block_size is not None else "# force block size: 8").ljust(23)
        + " # slices per block; default: HubbardExp::defaultBlockSize (k-slice products with condition number < e^6)",
        "",
        "measurements:                     # Executables/Hubbard/propagator",
        "  basis: charge                   # PPP ensembles exist only in the charge basis",
        f"  type: eigenbasis                # never spatial for tubes: (Nt, Nx, Nx) arrays, ~{gb:.2g} GB/configuration",
        f"  fermiWindow: {{below: {args.window[0]}, above: {args.window[1]}}}   # hopping eigenvectors "
        f"{_level('HOMO', -args.window[0])} .. {_level('LUMO', args.window[1])} with their degenerate partners",
        f"  Number Time Sources: {args.time_sources}",
    ]
    if args.all_time_sources:
        lines.append("  allTimeSources: true            # also from every time slice, to sinks at most maxTau away")
        if args.max_tau is not None:
            lines.append(f"  maxTau: {args.max_tau:g}".ljust(34) + "# in units of 1/kappa")
    if args.dressed_sources:
        lines.append("  dressedSources: true            # also source orbitals times the field of their time slice")
    if args.measure_every > 1:
        lines.append(f"  every: {args.measure_every}                        # measure configurations whose ID is a multiple")
    lines += [
        "",
        "fileIO:",
        f"  h5file: {h5}",
        "",
    ]
    return "\n".join(lines)


def write_symmetry(path, tube, bl, args, info, vectors=True):
    """Layout (lengths in units of a_CC, energies in units of kappa):
      translation_a1, translation_a2   perm[s] = image of site s under r -> r + a1 (a2), modulo the torus
      C2prime                          r -> -r about a hexagon centre (twofold axis perpendicular to the tube)
      sublattice, unrolled (Nx,2), positions (Nx,3), lattice_index (Nx,3) = (i, j, b)
      bloch/phases (Nk,2) = (k.a1, k.a2), bloch/k (Nk,2) cartesian (1/a_CC), first Brillouin zone
      bloch/energy (Nk,2) eps of band 0 (valence, -|f|) and band 1 (conduction, +|f|); eps = -(eigenvalue of K)
      bloch/valley (Nk,) +1 = K (k.a1, k.a2) = (2pi/3, -2pi/3), -1 = K'; bloch/valley_distance (1/a_CC)
      bloch/coefficients (Nk,2,2) [k, band, sublattice]; bloch/vectors (Nx,Nx) columns ordered by eps,
      bloch/column_k, column_band, column_energy (Nx,)
    The permutation operator (P psi)[perm[s]] = psi[s] has P psi_k = e^{-i k.a} psi_k."""
    import h5py
    with h5py.File(path, "w") as f:
        a = f.attrs
        a["n"], a["m"] = tube.n, tube.m
        if tube.cells is not None:
            a["cells"] = tube.cells
        a["torus"] = np.array([tube.p, tube.q])
        a["acc"], a["R"], a["L"], a["twist"] = tube.acc, tube.R, tube.L, tube.twist
        a["dR"], a["N"], a["Nx"] = tube.dR, tube.N, tube.Nx
        a["hopping energy"], a["U"], a["U_kappa"] = args.hopping_energy, args.U, args.U / args.hopping_energy
        a["dielectric"], a["form"] = args.dielectric, args.form      # with --potential: nan, "potential"
        if args.potential:
            a["potential"] = info["formula"] + " eV, r in Angstrom"
        a["gap_torus"], a["gap_infinite"], a["vmin_kappa"] = info["gap_torus"], info["gap_infinite"], info["vmin"]
        a["units"] = "lengths in a_CC (acc, R, L in Angstrom), energies in kappa = hopping energy, U in eV"
        a["description"] = write_symmetry.__doc__
        for name, P in (("translation_a1", tube.translation(1, 0)), ("translation_a2", tube.translation(0, 1))):
            f[name] = P
            f[name].attrs["order"] = tube.translation_order(*((1, 0) if name.endswith("a1") else (0, 1)))
        f["C2prime"] = tube.c2prime()
        f["sublattice"] = tube.sublattice
        f["unrolled"] = tube.unrolled / tube.acc
        f["positions"] = tube.positions / tube.acc
        f["lattice_index"] = tube.index
        g = f.create_group("bloch")
        for key in ("phases", "k", "energy", "valley", "valley_distance", "coefficients",
                    "column_k", "column_band", "column_energy"):
            g[key] = bl[key]
        g.attrs["f"] = "f(k) = 1 + exp(-i k.a1) + exp(-i k.a2); psi[s] = exp(i(k.a1 i_s + k.a2 j_s)) c[b_s]/sqrt(Ncell)"
        if vectors:
            d = g.create_dataset("vectors", (tube.Nx, tube.Nx), complex)
            for s in range(0, tube.Nx, 512):
                cols = np.arange(s, min(s + 512, tube.Nx))
                d[:, cols[0]:cols[-1] + 1] = tube.bloch_vectors(bl, cols)


def build(args, argv=(), verbose=True):
    """tube, V, Bloch data and header info for parsed arguments; runs the self-checks"""
    tube = Tube(args.n, args.m, cells=args.cells, torus=args.torus, acc=args.acc)
    potential, formula = read_potential(args.potential) if args.potential else (None, None)
    if potential:
        args.form, args.U, args.dielectric = "potential", float(potential(0.)), math.nan
    V = tube.interaction(args.U, args.dielectric, args.hopping_energy, args.form, potential)
    bl = tube.bloch()
    checks = self_check(tube, V, bl, verbose=verbose)
    info = dict(bipartite=is_bipartite(tube.Nx, tube.bonds), gap_torus=tube.free_gap(),
                gap_infinite=infinite_tube_gap(tube.n, tube.m), vmin=float(np.linalg.eigvalsh(V).min()),
                argv=list(argv), checks=checks, formula=formula)
    return tube, V, bl, info


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("n", type=int)
    p.add_argument("m", type=int)
    p.add_argument("-o", "--output", help="yml file to write (default: stdout, then no symmetry file)")
    p.add_argument("--cells", type=int, default=1, help="translational cells Nc along the axis (default torus)")
    p.add_argument("--torus", type=int, nargs=2, metavar=("p", "q"), default=None,
                   help="torus spanned by C and T' = p a1 + q a2 instead (twisted; writes form: explicit)")
    p.add_argument("--acc", type=float, default=1.42, help="C-C bond length a_CC in Angstrom = length unit")
    p.add_argument("--U", type=float, default=11.26, help="on-site interaction in eV")
    p.add_argument("--dielectric", type=float, default=1.0, help="epsilon for x != y")
    p.add_argument("--hopping-energy", type=float, default=2.7, help="kappa in eV")
    p.add_argument("--form", choices=FORMS, default="ohno")
    p.add_argument("--potential", metavar="FILE", help="V(r) from a json file instead of --form, --U, --dielectric (see above)")
    p.add_argument("--beta", type=float, default=24.0, help="inverse temperature in units of 1/kappa")
    p.add_argument("--Nt", type=int, default=96)
    p.add_argument("--autotune", action=argparse.BooleanOptionalAction, default=True,
                   help="HMC: autotune (default true); --no-autotune: plain run with the fixed Nmd")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--Ntherm", type=int, default=500)
    p.add_argument("--Nconf", type=int, default=1000)
    p.add_argument("--Nmd", type=int, default=10)
    p.add_argument("--force-scan", choices=("tree", "blocked"), default="blocked")
    p.add_argument("--block-size", type=int, default=None, help="force block size (default: HubbardExp::defaultBlockSize in NSL)")
    p.add_argument("--time-sources", type=int, default=4, help="measurements: Number Time Sources (0: only --all-time-sources)")
    p.add_argument("--all-time-sources", action="store_true",
                   help="measurements: allTimeSources, every time slice as a source for sinks at most --max-tau away")
    p.add_argument("--max-tau", type=float, default=None,
                   help="measurements: maxTau of --all-time-sources in 1/kappa (default: that of the propagator program, 8)")
    p.add_argument("--dressed-sources", action="store_true",
                   help="measurements: dressedSources, also source orbitals times the auxiliary field of their time slice")
    p.add_argument("--window", type=int, nargs=2, default=[1, 0], metavar=("BELOW", "ABOVE"),
                   help="measurements: fermiWindow levels below HOMO and above LUMO (default 1 0: HOMO-1 .. LUMO; "
                        "1 1 adds LUMO+1, needed for zero-momentum pairs beyond the band edge on tubes of 2+ cells)")
    p.add_argument("--measure-every", type=int, default=1, help="measurements: every N (default 1: every configuration)")
    p.add_argument("--bridge", action="store_true", help="multi-slice bridge link")
    p.add_argument("--bridge-theta", type=float, default=0.9 * math.pi,
                   help="bridge angle theta in radians (default 0.9 pi, as ppp_geometry.py; 1/Lambda <= 1/cos^2(theta/2))")
    p.add_argument("--bridge-slice", default="all", help="bridge slice: a time slice or `all` (default)")
    p.add_argument("--mode-flips", type=int, default=0, help="HMC: mode flips per trajectory (default 0)")
    p.add_argument("--h5file", default=None)
    p.add_argument("--symmetry", action=argparse.BooleanOptionalAction, default=True,
                   help="write <yml stem>_symmetry.h5 next to the yml (default)")
    p.add_argument("--bloch-vectors", action=argparse.BooleanOptionalAction, default=True,
                   help="store the Nx x Nx Bloch vectors in the symmetry file (default; they follow from "
                        "bloch/phases and bloch/coefficients)")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser().parse_args(argv)
    if args.torus is not None and args.cells != 1:
        raise SystemExit("--cells and --torus exclude each other")
    if args.potential and any(getattr(args, k) != parser().get_default(k) for k in ("form", "U", "dielectric")):
        raise SystemExit("--potential replaces --form, --U and --dielectric")
    if args.block_size is not None and args.block_size < 1:
        raise SystemExit("--block-size must be >= 1")
    tube, V, bl, info = build(args, argv)
    if args.output and args.symmetry:
        info["symmetry"] = os.path.splitext(args.output)[0] + "_symmetry.h5"
    text = yml_text(tube, args, V, info)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
        print(f"wrote {args.output}", file=sys.stderr)
        if info.get("symmetry"):
            write_symmetry(info["symmetry"], tube, bl, args, info, vectors=args.bloch_vectors)
            print(f"wrote {info['symmetry']}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

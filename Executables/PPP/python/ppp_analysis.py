#!/usr/bin/env python3
"""Analysis of reduced PPP ensembles (the output of ppp_reduce.py), used by the notebook
Executables/PPP/analysis/ppp_ensemble_analysis.ipynb. Tests: test_ppp_analysis.py.

Data model
  Chain   one reduced file, i.e. one Markov chain (<run>_cNN.h5)
  Run     the chains of one input file (same physics, different seeds), e.g. perylene_ohno_b32_Nt128

Statistics
  Configurations are averaged in bins of `binsize` consecutive configurations of a chain; the bins of
  all chains of a run are the samples of a jackknife (jackknife, jk_error, jk_apply). Choose the bin
  size from the integrated autocorrelation times (tau_int) so that bins are independent. Files reduced
  with --bin B hold bins of B configurations already: binsize must then be a multiple of B, and
  `discard` is rounded up to whole bins of the file for the correlators (the history keeps it exactly).
  Jackknife errors need a finite variance. Near zeros of the fermion determinant, observables quadratic
  in G (equal-time spin/charge correlations, all two-body correlators) can have tails P(|O| > y) ~ y^-3/2,
  i.e. infinite variance; tail_stats and tail_curve measure the tail exponent.

Bridge link (chains generated with `HMC: bridge:`; src/NSL/MarkovChain/bridgeLink.tpp)
  The reduced files then hold bins of weight * O with the weight 1/Lambda of every configuration, and the bins
  of the weight (`weights`). The estimate is the ratio sum_b (wO)_b / sum_b w_b over all bins of a run. Every
  accessor that returns bins (Chain/Run.onebody, .equaltime, exciton_bins, pp_bins) returns pseudo-bins of that
  ratio (reweight): their leave-one-out means are the leave-one-out ratios, so the mean, jk_apply and every
  function of bin averages (GEVP, fits) need no change. Files without weights (or all weights 1) are returned
  as they are. bridge_check compares <1/Lambda> with 1/<Lambda-operator> (built-in consistency check).

Phase (runs at mu != 0 or with an offset: attrs/phase = 1)
  The action is complex and the HMC samples e^{-Re S}; the reduced files hold bins of w O with the complex weight
  w = e^{-i Im S}, and `weights` holds the bins of w. The same pseudo-bins (reweight) give <O> = sum (wO) / sum w;
  they are complex, and every accessor takes the real part only after the ratio. The exact <O> of a Hermitian O is
  real: the target ensemble e^{-S} is invariant under Re phi -> -Re phi, which conjugates S and G. phase_summary gives
  the average phase <e^{-i Im S}> of a run; its relative error sets the cost of the reweighting.
  An imaginary chemical potential (attrs/mu_imag) keeps the action real (no phase), but the expectation values are
  complex: observables odd under charge conjugation are imaginary, e.g. <Q>. equaltime(..., real=False) keeps them.

Single-particle correlators (charge basis, orbital basis of ppp_reduce.py, per symmetry class)
  addition  A_ab(t) = <c_a(t) c^+_b(0)>   ~ sum_n e^{-(E_{N+1,n} - E_N) t}   (electron added)
  removal   R_ab(t) = <c^+_a(t) c_b(0)>   ~ sum_n e^{-(E_{N-1,n} - E_N) t}   (electron removed)
  Both use both stored time directions: A(t) = [F(t) - B(Nt-t)]/2, R(t) = [-B(t)^T + F(Nt-t)^T]/2,
  with F(t) = G(s+t, s) and B(t) = G(s, s+t) of ppp_reduce.py. Only the real, symmetric part is kept:
  the ensemble is invariant under phi -> -phi (Re phi -> -Re phi with a phase), which conjugates G, and the orbitals
  are real.
  At mu = 0 on a bipartite lattice, particle-hole conjugation gives, on every configuration,
  R_{v v'}(t) = A_{c c'}(t)^* for the valence orbitals v = (-1)^x c (checked to 1e-14 on the data):
  the removal spectrum of a class is the addition spectrum of the partner class.
  Energies are ratios E / kappa with the hopping kappa; imaginary time tau = delta * t in [0, beta)
  (t the time slice, delta = beta / Nt), in units of 1 / kappa. The functions take time slices; the notebook's
  settings are times tau, converted per run by tau_slice, tau_window and probe_slice, so that runs at several
  delta (several Nt, for the continuum limit) are analysed at the same physical times.
"""

import glob
import os
import re
import sys

import numpy as np
import scipy.linalg as sla
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_autocorr  # noqa: E402

RUN_RE = re.compile(r"^(?P<run>.+)_c(?P<chain>\d+)$")

# categorical colours in fixed order (blue, orange, aqua, yellow, magenta, green, violet, red);
# a run or chain keeps its slot in every figure
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------

def _dirs(data_dir):
    """a directory or a list of directories -> list"""
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def find_runs(data_dir):
    """{run: [reduced files]} for the files <run>_cNN.h5 (or <run>.h5) in data_dir (a directory or a list of
    directories, e.g. the same system at several Nt), sorted"""
    runs = {}
    paths = [p for d in _dirs(data_dir) for p in glob.glob(os.path.join(os.path.expanduser(d), "*.h5"))]
    for path in sorted(paths):
        tag = os.path.splitext(os.path.basename(path))[0]
        m = RUN_RE.match(tag)
        runs.setdefault(m.group("run") if m else tag, []).append(path)
    return runs


def bin_mean(x, binsize):
    """average consecutive blocks of `binsize` along axis 0 (a remainder is dropped)"""
    nb = len(x) // binsize
    return np.asarray(x[: nb * binsize]).reshape(nb, binsize, *np.shape(x)[1:]).mean(axis=1)


def bridge_slice(v):
    """the bridge slice of a reduced file's attribute: an int, or "all" for the multi-slice bridge (as
    ppp_reduce.bridge_slice)"""
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v[()]
    if isinstance(v, bytes):
        v = v.decode()
    return "all" if isinstance(v, str) and v.strip() == "all" else int(v)


def reweight(num, w):
    """pseudo-bins of the reweighted estimator sum_b num_b / sum_b w_b (bridge link, phase).

    num: (n, ...) bins of weight * O; w: (n,) bins of the weight. With r_(j) = (sum num - num_j) / (sum w - w_j),
    the ratio without bin j, the pseudo-bins p_j = n mean_k r_(k) - (n - 1) r_(j) have leave-one-out means equal to
    r_(j) exactly; their mean, the mean of the r_(j), differs from the full ratio only at second order. num is
    returned unchanged if every weight is 1. Complex weights (phase) give complex pseudo-bins: take real parts
    afterwards, never of num before."""
    w = np.asarray(w)
    if not np.iscomplexobj(w):
        w = w.astype(float)
    if np.all(w == 1.0):
        return num
    num = np.asarray(num)
    if len(w) != len(num):
        raise ValueError(f"{len(num)} bins but {len(w)} weights")
    n = len(w)
    r = (num.sum(axis=0)[None] - num) / (w.sum() - w).reshape((n,) + (1,) * (num.ndim - 1))
    return n * r.mean(axis=0)[None] - (n - 1) * r


def ratio_loo(num, w):
    """leave-one-out ratio estimates r_(j) = (sum_b num_b - num_j) / (sum_b w_b - w_j), (n, ...) (num: bins of
    weight * O, w: bins of the weight; weights all 1: the plain leave-one-out means)."""
    num, w = np.asarray(num), np.asarray(w)
    if not np.iscomplexobj(w):
        w = w.astype(float)
    if len(w) != len(num):
        raise ValueError(f"{len(num)} bins but {len(w)} weights")
    n = len(w)
    return (num.sum(axis=0)[None] - num) / (w.sum() - w).reshape((n,) + (1,) * (num.ndim - 1))


def pseudo_bins(loo):
    """pseudo-bins p_j = n mean_k s_(k) - (n - 1) s_(j) whose leave-one-out means are the given leave-one-out
    estimates s_(j) exactly (as in reweight), so that jackknife() of them reproduces any function evaluated per
    leave-one-out sample."""
    loo = np.asarray(loo)
    n = len(loo)
    return n * loo.mean(axis=0)[None] - (n - 1) * loo


def default_binsize(chains, target=200):
    """bin size (configurations) for about `target` jackknife bins over a run's WickChains: bins never cross
    chains, so the size divides the shortest chain into round(target / n_chains) bins (at least one), rounded
    down to a multiple of the stored bin. A total-count rule (n_configs // target) can exceed half a chain and
    leave most of every chain unused (V1 of the singlet-fission validation: 390 of 620 per chain)."""
    b = chains[0].bin
    per = max(1, round(target / len(chains)))
    shortest = min(c.nbins for c in chains) * b
    return max(b, shortest // per // b * b)


def _binned_dataset(ds, binsize, start=0, t=None):
    """bin averages of an h5 dataset along axis 0 (from `start`); with t, only that index of axis 1 (time slice)"""
    nb = (ds.shape[0] - start) // binsize
    shape = ds.shape[1:] if t is None else ds.shape[2:]
    out = np.empty((nb, *shape), dtype=np.result_type(ds.dtype, np.float64))
    for b in range(nb):
        rows = slice(start + b * binsize, start + (b + 1) * binsize)
        out[b] = (ds[rows] if t is None else ds[rows, t]).mean(axis=0)
    return out


def addition_removal(F, B):
    """addition and removal correlators (..., Nt, m, m) from the forward and backward ones; see module doc"""
    F, B = np.real(F), np.real(B)
    Nt, m = F.shape[-3], F.shape[-1]
    T = lambda X: np.swapaxes(X, -1, -2)                       # noqa: E731
    A, R = np.empty_like(F), np.empty_like(F)
    A[..., 0, :, :] = F[..., 0, :, :]
    R[..., 0, :, :] = np.eye(m) - T(F[..., 0, :, :])
    back = Nt - np.arange(1, Nt)
    A[..., 1:, :, :] = 0.5 * (F[..., 1:, :, :] - B[..., back, :, :])
    R[..., 1:, :, :] = 0.5 * (-T(B[..., 1:, :, :]) + T(F[..., back, :, :]))
    return 0.5 * (A + T(A)), 0.5 * (R + T(R))


class Chain:
    """One reduced file. Monte Carlo history is loaded at once; correlators on request, binned.
    The first `discard` configurations are left out everywhere (for files with bins of B configurations,
    the correlators drop the first ceil(discard / B) bins)."""

    def __init__(self, path, discard=0):
        self.path = path
        self.discard = d = int(discard)
        self.tag = os.path.splitext(os.path.basename(path))[0]
        m = RUN_RE.match(self.tag)
        self.run = m.group("run") if m else self.tag
        with h5py.File(path, "r") as f:
            a = f.attrs
            self.name, self.Nt, self.Nx = str(a["name"]), int(a["Nt"]), int(a["Nx"])
            self.beta, self.delta, self.mu = float(a["beta"]), float(a["delta"]), float(a["mu"])
            self.mu_imag = float(a.get("mu_imag", 0.0))
            self.sources = np.array(a["sources"])
            self.bin = int(a.get("bin", 1))                  # configurations per stored bin (stage 1 --bin)
            self.skip = -(-d // self.bin)                    # bins dropped at the start (ceil)
            self.nbins_file = int(a.get("n_bins", a["n_configs"])) - self.skip
            self.yml_text = str(a["input_yml_text"])
            self.K, self.V = f["lattice/K"][()], f["lattice/V"][()]
            self.positions = f["lattice/positions"][()]
            self.V_eigenvalues = f["lattice/V_eigenvalues"][()]
            self.sublattice = f["lattice/sublattice"][()] if "lattice/sublattice" in f else None
            self.U, self.eps = f["orbitals/U"][()], f["orbitals/eps"][()]
            names = [s.decode() for s in f["orbitals/class_names"][()]]
            self.orbital_class = np.array([names[c] for c in f["orbitals/class"][()]])
            self.partner = f["orbitals/partner"][()]
            self.classes = {c: f[f"onebody/{c}/orbitals"][()] for c in f["onebody"]}
            cfg = f["config"]
            self.ids = cfg["id"][d:]
            self.S = cfg["S"][d:].real
            self.S_imag = cfg["S"][d:].imag
            self.S_gauge = cfg["S_gauge"][d:]
            self.S_fermion = self.S - self.S_gauge
            self.field_modes = cfg["field_modes"][d:]
            self.acceptance = cfg["acceptanceProbability"][d:]
            self.detsign = cfg["detsign"][d:]
            self.has_weights = "weights" in f
            self.phase = bool(int(a.get("phase", 0)))           # complex weights e^{-i Im S} (mu != 0 or offset)
            self.bridge = (float(a["bridge_theta"]), bridge_slice(a["bridge_slice"])) if int(a.get("bridge", 0)) else None
            self.bridge_lambda = cfg["bridge_lambda"][d:] if "bridge_lambda" in cfg else None
            self.checks = dict(f["checks"].attrs)
            self.has_noninteracting = "noninteracting" in f
            c0 = next(iter(f["onebody"]))
            self.probe_slices = (f["onebody"].attrs["probe_slices"][()]
                                 if f"onebody/{c0}/addition_probe" in f else np.array([], int))
        self.n = len(self.ids)

    def rebin(self, binsize):
        """binsize (configurations) in units of the stored bins; it must be a multiple of the file's bin"""
        if binsize % self.bin:
            raise ValueError(f"{self.tag}: bin size {binsize} is not a multiple of the {self.bin} configurations "
                             f"per bin of the reduced file")
        return binsize // self.bin

    def nbins(self, binsize):
        return self.nbins_file // self.rebin(binsize)

    def __repr__(self):
        return f"Chain({self.tag}, {self.n} configurations)"

    def weights(self, binsize):
        """bin averages of the weight, (nbins,): 1/Lambda (bridge link), e^{-i Im S} (phase; complex), or ones"""
        r = self.rebin(binsize)
        if not self.has_weights:
            return np.ones(self.nbins_file // r)
        with h5py.File(self.path, "r") as f:
            return _binned_dataset(f["weights"], r, self.skip)

    def onebody_raw(self, cls, binsize):
        """binned forward and backward correlators as stored (bins of weight * O), each (nbins, Nt, m, m)"""
        r = self.rebin(binsize)
        with h5py.File(self.path, "r") as f:
            return (_binned_dataset(f[f"onebody/{cls}/forward"], r, self.skip),
                    _binned_dataset(f[f"onebody/{cls}/backward"], r, self.skip))

    def onebody(self, cls, binsize):
        """binned addition and removal correlators of a symmetry class, each (nbins, Nt, m, m) (pseudo-bins of
        this chain alone with the bridge link)"""
        F, B = self.onebody_raw(cls, binsize)
        w = self.weights(binsize)
        return addition_removal(reweight(F, w), reweight(B, w))

    def onebody_element(self, cls, a, t, kind="addition"):
        """per-configuration A_aa(t) or R_aa(t) of the a-th orbital of the class (for tau_int); from the
        stored correlators if they are per configuration, otherwise from the probes (addition only, t one
        of probe_slices)"""
        if self.bin > 1:
            if kind != "addition" or t not in self.probe_slices:
                raise ValueError(f"{self.tag}: correlators are stored in bins of {self.bin}; per configuration only "
                                 f"the addition probes at t = {list(self.probe_slices)} exist")
            k = int(np.nonzero(self.probe_slices == t)[0][0])
            with h5py.File(self.path, "r") as f:
                return np.asarray(f[f"onebody/{cls}/addition_probe"][self.discard:, k, a], float)
        with h5py.File(self.path, "r") as f:
            F, B, d = f[f"onebody/{cls}/forward"], f[f"onebody/{cls}/backward"], self.discard
            if kind == "addition":
                x = 0.5 * (F[d:, t, a, a] - B[d:, self.Nt - t, a, a]) if t else F[d:, 0, a, a]
            else:
                x = 0.5 * (-B[d:, t, a, a] + F[d:, self.Nt - t, a, a]) if t else 1 - F[d:, 0, a, a]
        return np.real(x)

    def noninteracting_onebody(self, cls):
        """addition and removal correlators for phi = 0, each (Nt, m, m)"""
        with h5py.File(self.path, "r") as f:
            g = f[f"noninteracting/onebody/{cls}"]
            return addition_removal(g["forward"][()], g["backward"][()])

    def equaltime_raw(self, binsize):
        """binned equal-time G, ss, qq as stored (bins of weight * O, complex), each (nbins, Nx, Nx)"""
        r = self.rebin(binsize)
        with h5py.File(self.path, "r") as f:
            return tuple(_binned_dataset(f[f"equaltime/{k}"], r, self.skip) for k in ("G", "ss", "qq"))

    def equaltime(self, binsize, real=True):
        """binned equal-time G = <c c^+>, <s_x s_y>, <q_x q_y> (real parts; complex with real=False, e.g. at an imaginary
        chemical potential), each (nbins, Nx, Nx) (pseudo-bins of this chain alone with the bridge link or a phase)"""
        w = self.weights(binsize)
        return tuple(np.real(p) if real else p for p in (reweight(x, w) for x in self.equaltime_raw(binsize)))


class Run:
    """The chains of one run; bins of all chains are concatenated (chain order) for the jackknife."""

    def __init__(self, name, paths, discard=0):
        self.name = name
        self.chains = [Chain(p, discard) for p in paths]
        c0 = self.chains[0]
        for c in self.chains[1:]:
            assert (c.Nt, c.Nx, c.beta) == (c0.Nt, c0.Nx, c0.beta), f"{c.tag} differs from {c0.tag}"
            assert np.allclose(c.U, c0.U), f"{c.tag}: orbital basis differs from {c0.tag}"
        for c in self.chains[1:]:
            assert c.bridge == c0.bridge, f"{c.tag}: bridge link {c.bridge} differs from {c0.tag} ({c0.bridge})"
            assert c.phase == c0.phase, f"{c.tag}: phase weights differ from {c0.tag}"
        for k in ("Nt", "Nx", "beta", "delta", "mu", "U", "eps", "orbital_class", "partner", "classes",
                  "positions", "sublattice", "K", "V", "V_eigenvalues", "yml_text", "has_noninteracting", "bridge",
                  "phase", "mu_imag"):
            setattr(self, k, getattr(c0, k))
        self.label = name

    def __repr__(self):
        return f"Run({self.name}: {len(self.chains)} chains, {sum(c.n for c in self.chains)} configurations)"

    @property
    def n(self):
        return sum(c.n for c in self.chains)

    def weights(self, binsize):
        """weights of all bins (chain order): 1/Lambda, e^{-i Im S} (phase) or ones, as Chain.weights"""
        return np.concatenate([c.weights(binsize) for c in self.chains])

    def onebody(self, cls, binsize):
        """binned (A, R) of all chains, concatenated: (nbins_total, Nt, m, m) each (with the bridge link: pseudo-bins
        of the ratio over all bins of the run)"""
        parts = [c.onebody_raw(cls, binsize) for c in self.chains]
        w = self.weights(binsize)
        F, B = (reweight(np.concatenate([p[k] for p in parts]), w) for k in range(2))
        return addition_removal(F, B)

    def equaltime(self, binsize, real=True):
        """binned equal-time G, <s s>, <q q> of all chains (real parts of the pseudo-bins of the run-wide ratio; complex
        with real=False)"""
        parts = [c.equaltime_raw(binsize) for c in self.chains]
        w = self.weights(binsize)
        out = (reweight(np.concatenate([p[k] for p in parts]), w) for k in range(3))
        return tuple(np.real(x) if real else x for x in out)

    def chain_of_bins(self, binsize):
        return np.concatenate([np.full(c.nbins(binsize), i) for i, c in enumerate(self.chains)])


def load_runs(data_dir, order=None, discard=0):
    """{run name: Run}; `order` (list of run names) fixes the order (and colour slots) of the runs;
    `discard`: configurations dropped at the start of every chain (a number, or {run: number})"""
    found = find_runs(data_dir)
    names = [n for n in (order or []) if n in found] + sorted(n for n in found if n not in (order or []))
    disc = discard if isinstance(discard, dict) else {n: discard for n in names}
    return {n: Run(n, found[n], disc.get(n, 0)) for n in names}


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------

def jackknife(bins):
    """leave-one-out means of the bins (axis 0)"""
    bins = np.asarray(bins)
    return (bins.sum(axis=0)[None] - bins) / (len(bins) - 1)


def jk_error(samples):
    s = np.asarray(samples)
    n = len(s)
    return np.sqrt((n - 1) / n * np.sum(np.abs(s - s.mean(axis=0)) ** 2, axis=0))


def jk_apply(f, bins):
    """(f(mean), jackknife error, jackknife samples) of a function of the bin average"""
    full = f(np.mean(bins, axis=0))
    samples = np.array([f(s) for s in jackknife(bins)])
    return full, jk_error(samples), samples


def mean_error(x, binsize=1):
    """mean and error of a series (error from bins of binsize)"""
    b = bin_mean(np.asarray(x), binsize)
    return b.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(len(b))


def tau_int(x):
    """integrated autocorrelation time (Gamma method, U. Wolff) and its error, in units of configurations"""
    tau, dtau, _ = ppp_autocorr.gamma_method(np.asarray(x, float))
    return tau, dtau


def tau_int_binned(x, binsizes):
    """tau_int estimated from the variance of bin averages, for each bin size (catches long excursions)"""
    return np.array([ppp_autocorr.tau_binned(np.asarray(x, float), b) for b in binsizes])


def consistency(means, errors):
    """weighted mean, its error, chi^2 / dof and dof of independent estimates (e.g. of different chains)"""
    means, errors = np.asarray(means, float), np.asarray(errors, float)
    w = 1 / errors ** 2
    m = np.sum(w * means) / np.sum(w)
    dof = len(means) - 1
    chi2 = np.sum(w * (means - m) ** 2)
    return m, 1 / np.sqrt(np.sum(w)), (chi2 / dof if dof else np.nan), dof


def chain_agreement(means, errors, weights):
    """run mean of independent chains and the agreement of their means. The mean is sum_c W_c m_c / sum_c W_c with
    W_c the number of configurations of chain c (then it is the mean over all configurations), or its sum of
    bridge-link weights 1/Lambda for chain means that are reweighted means (then it is the run-wide ratio). Returns
    (mean, jackknife error over chains, chi^2/dof of the chain means about the mean, pulls (m_c - mean)/e_c).
    Unlike the error-weighted mean of `consistency`, it is not biased when the chain errors come from few bins
    (they then fluctuate with the chain means)."""
    m, e, W = (np.asarray(a, float) for a in (means, errors, weights))
    mean = float(np.sum(W * m) / np.sum(W))
    if len(m) < 2:
        return mean, float(e[0]), np.nan, np.zeros(1)
    jk = (np.sum(W * m) - W * m) / (np.sum(W) - W)
    pulls = (m - mean) / e
    return mean, float(jk_error(jk)), float(np.sum(pulls ** 2) / (len(m) - 1)), pulls


def sign_census(chain):
    """counts of determinant signs and number of sign changes along the chain (computed configurations only;
    with the bridge link: counts of the sampled ensemble, see minus_fraction)"""
    s = chain.detsign[chain.detsign != 0]
    return dict(chain=chain.tag, computed=len(s), plus=int(np.sum(s > 0)), minus=int(np.sum(s < 0)),
                changes=int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0)


def config_weights(chain):
    """weights per configuration, (n,): 1/Lambda (bridge link) times e^{-i Im S} (phase; complex); None if all are 1"""
    w = None if chain.bridge_lambda is None else 1 / np.asarray(chain.bridge_lambda, float)
    if chain.phase:
        ph = np.exp(-1j * np.asarray(chain.S_imag, float))
        w = ph if w is None else w * ph
    return w


def phase_summary(run, binsize):
    """average phase <e^{-i Im S}> of a run (all chains; bins of `binsize` configurations): (Re, jackknife error of
    Re, Im, error of Im, N). The relative error of Re grows like 1/(Re sqrt(N)): the cost of the reweighting."""
    bins = np.concatenate([bin_mean(np.exp(-1j * np.asarray(c.S_imag, float)), binsize) for c in run.chains])
    jk = jackknife(bins)
    return (float(bins.mean().real), float(jk_error(jk.real)), float(bins.mean().imag), float(jk_error(jk.imag)),
            int(sum(c.n for c in run.chains)))


def reweighted_series(x, w):
    """per-configuration series of a reweighted mean (bridge link, phase): u = R + w (x - R) / mean(w) with
    R = sum w x / sum w. The plain mean of u is R exactly, and its fluctuations are those of the ratio estimator
    to first order, so autocorrelation times, bin errors and tails computed from u are those of the reweighted mean.
    Complex weights (phase): the real part of u, whose mean is Re R. Without weights (w = None) x itself."""
    if w is None:
        return np.asarray(x)
    x, w = np.asarray(x, float), np.asarray(w)
    R = np.sum(w * x) / np.sum(w)
    u = R + w * (x - R) / w.mean()
    return np.real(u) if np.iscomplexobj(u) else u


def minus_fraction(chains):
    """fraction of the computed configurations at determinant sign -1 over the chains of a run, reweighted by
    1/Lambda with the bridge link (the fraction in the target ensemble), and its jackknife error over chains
    (nan for a single chain)"""
    num, den = [], []
    for c in chains:
        ok = c.detsign != 0
        w = None if c.bridge_lambda is None else 1 / np.asarray(c.bridge_lambda, float)   # bridge link only (mu = 0)
        w = np.ones(c.n) if w is None else w
        num.append(np.sum(w[ok] * (c.detsign[ok] < 0)))
        den.append(np.sum(w[ok]))
    num, den = np.array(num), np.array(den)
    if den.sum() <= 0:
        return np.nan, np.nan
    if len(num) < 2:
        return float(num.sum() / den.sum()), np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        jk = (num.sum() - num) / (den.sum() - den)
    return float(num.sum() / den.sum()), float(jk_error(jk))


def bridge_summary(chain):
    """bridge-link weights 1/Lambda of a chain, per configuration: range, bound 1/cos^2(theta/2), mean and
    N_eff / N = (sum w)^2 / (N sum w^2); None without the bridge link"""
    if chain.bridge_lambda is None:
        return None
    w = 1 / np.asarray(chain.bridge_lambda, float)
    return dict(chain=chain.tag, theta=chain.bridge[0], slice=chain.bridge[1], n=len(w), w_min=float(w.min()),
                w_max=float(w.max()), w_bound=float(1 / np.cos(chain.bridge[0] / 2) ** 2), w_mean=float(w.mean()),
                neff_frac=float(w.sum() ** 2 / (w ** 2).sum() / len(w)))


def bridge_check(run, binsize):
    """built-in check of the bridge link: the sampled ensemble has <1/Lambda> = 1 / <Lambda-op> of the target, with
    Lambda-op = cos(theta) + (1 - cos(theta)) mean_x s_x^2 (the local moment at theta = pi/2). Returns
    ((<1/Lambda>, error), (1/<Lambda-op>, error)); the two estimates use the same data, so they are correlated.
    Multi-slice bridge (slice "all"): no check. Lambda_all of a configuration is Lambda-op evaluated with its
    local moment averaged over all slices, which is what the equal-time data hold, so the two agree identically
    (for every theta); compare <1/Lambda> with 1/<s^2> from elsewhere (exact, or another ensemble)."""
    if run.phase:                           # the identity needs Lambda-op of a real action (mu = 0, real field)
        return (np.nan, np.nan), (np.nan, np.nan)
    theta = run.bridge[0]
    w = run.weights(binsize)
    direct = (float(w.mean()), float(w.std(ddof=1) / np.sqrt(len(w))))
    _, ss, _ = run.equaltime(binsize)
    s2 = np.real(np.trace(ss, axis1=1, axis2=2)) / run.Nx
    est, err, _ = jk_apply(lambda m: 1 / (np.cos(theta) + (1 - np.cos(theta)) * m), s2)
    return direct, (float(est), float(err))


# ----------------------------------------------------------------------------------------------
# spectroscopy
# ----------------------------------------------------------------------------------------------

def effective_energy(c, delta):
    """E_eff(t) = log(c(t) / c(t+1)) / delta along the last axis (time); NaN where undefined"""
    c = np.asarray(c, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(c[..., :-1] / c[..., 1:]) / delta


def gevp_vectors(C, t0, td, rcond=1e-10):
    """generalized eigenvectors of C(td) v = lambda C(t0) v for a symmetric correlator matrix C (Nt, m, m),
    sorted by decreasing lambda (lowest energy first); normalized so that v^T C(t0) v = 1.
    C(t0) must be positive definite. If it is not (noise, or operators that are linearly dependent within the
    statistics), its eigen-directions with eigenvalue <= rcond times the largest are dropped and the GEVP is solved
    on the rest, so fewer than m vectors come back."""
    A, B0 = 0.5 * (C[td] + C[td].T), 0.5 * (C[t0] + C[t0].T)
    lam, Q = np.linalg.eigh(B0)
    keep = lam > rcond * lam.max()
    if keep.all():
        w, v = sla.eigh(A, B0)
    else:
        P = Q[:, keep] / np.sqrt(lam[keep])
        w, u = np.linalg.eigh(P.T @ A @ P)
        v = P @ u
    return v[:, np.argsort(w)[::-1]]


def gevp_project(C, v):
    """diagonal correlators v_n^T C(t) v_n of the GEVP states: (..., Nt, m) -> (..., Nt, nstates)"""
    return np.einsum("an,...tab,bn->...tn", v, C, v)


def particle_hole_symmetric(run, tol=1e-12):
    """True at mu = 0 on a bipartite lattice. Then R_vv'(t) = A_cc'(t)^* on every configuration for v = (-1)^x c,
    so the removal spectrum is the mirror image of the addition spectrum and need not be analyzed separately."""
    return abs(run.mu) < tol and run.sublattice is not None


def orbital_selection(run, cls, kind):
    """indices (within the class block) of the orbitals used for addition (eps > 0) or removal (eps < 0)"""
    eps = run.eps[run.classes[cls]]
    return np.nonzero(eps > 0)[0] if kind == "addition" else np.nonzero(eps < 0)[0]


def fit_exp(c, err, delta, window, rtol=1e-10):
    """fit c(t) = Z exp(-E t delta) on t in [window[0], window[1]] (uncorrelated weights); returns (E, Z).
    Points with c <= 0, non-finite c or err <= 0 are left out and counted in fit_exp.masked, a running total that
    callers reset and report (inside a jackknife a fluctuating point can drop out of one sample; review R3, F4);
    with fewer than 2 points left: (nan, nan).
    Points without statistical error (err <= rtol c: an error set by rounding, e.g. the GEVP-projected correlator at
    t0 when every jackknife sample solves its own GEVP, which is 1 by normalization) are left out too and counted
    in fit_exp.exact: their weight (c / err)^2 would come from rounding and swamp the fit (2026-12-20: with t0 in
    the window the fitted energy kept about 3 digits and moved by 0.1-0.3 sigma between machines)."""
    t = np.arange(window[0], window[1] + 1)
    y, s = np.asarray(c)[t], np.asarray(err)[t]
    mask = (y > 0) & np.isfinite(y) & (s > 0)
    fit_exp.masked += int((~mask).sum())
    exact = mask & (s <= rtol * y)
    fit_exp.exact += int(exact.sum())
    mask &= ~exact
    if mask.sum() < 2:
        return np.nan, np.nan
    t, y, s = t[mask], y[mask], s[mask]
    # linear least squares for log c with weights (c / err)^2
    w = (y / s) ** 2
    Amat = np.vstack([np.ones_like(t, dtype=float), -t * delta]).T
    coef = np.linalg.lstsq(Amat * np.sqrt(w)[:, None], np.log(y) * np.sqrt(w), rcond=None)[0]
    return coef[1], np.exp(coef[0])


fit_exp.masked = 0
fit_exp.exact = 0


def signal_window(c, err, window, max_rel_err):
    """`window` cut at the first time slice where c <= 0 or err/c > max_rel_err; None if < 3 slices remain"""
    t1, t2 = window
    end = t1 - 1
    for t in range(t1, min(t2, len(c) - 1) + 1):
        if not (c[t] > 0 and err[t] < max_rel_err * c[t]):
            break
        end = t
    return (t1, end) if end - t1 >= 2 else None


# Analysis settings are imaginary times tau in units of 1/kappa, the same physical times at every Nt (needed to
# compare runs at several delta, e.g. for the continuum limit); these convert them to the time slices of one run.

def tau_slice(tau, delta, setting="tau"):
    """time slice t = tau / delta; tau must lie on the time grid of the run (ValueError otherwise, naming the
    setting): a rounded GEVP time would differ between runs at different delta"""
    t = float(tau) / delta
    k = int(round(t))
    if abs(t - k) > 1e-6:
        raise ValueError(f"{setting} = {tau:g} is not a multiple of delta = {delta:g} (tau / delta = {t:.4g}); "
                         f"choose a time on the grid of every run")
    return k


def tau_window(window, delta):
    """fit window (first tau, last tau) -> the time slices inside it, (ceil(first / delta), floor(last / delta))"""
    a, b = window
    return int(np.ceil(a / delta - 1e-6)), int(np.floor(b / delta + 1e-6))


def probe_slice(chain, tau):
    """time slice of the per-configuration correlator nearest to tau: for files reduced with --bin, the stored
    probe slice nearest to tau (only those exist per configuration); otherwise round(tau / delta)"""
    probes = np.asarray(getattr(chain, "probe_slices", ()), int)          # stage-2 chains: every slice is stored
    if chain.bin > 1 and len(probes):
        return int(probes[np.argmin(np.abs(probes * chain.delta - tau))])
    return int(round(tau / chain.delta))


def action_densities(chain):
    """intensive forms of the action per configuration, comparable between runs at different Nt (and Nx):
      s   = (S - Nx Nt / 2) / (Nx beta)   S = S_gauge + S_fermion relative to the value Nx Nt / 2 of S_gauge without
                                          fermions (Nx Nt independent Gaussian components), per site and unit of tau
      s_F = S_fermion / (Nx beta)         -log|det M|^2 per site and unit of tau
    Both scale with Nx beta and converge at fixed beta as delta -> 0, while S / (Nx Nt) does not (it approaches
    1/2 + O(delta)). Units of kappa."""
    v = chain.Nx * chain.beta
    return (chain.S - 0.5 * chain.Nx * chain.Nt) / v, chain.S_fermion / v


def state_energies(C_bins, delta, t0, td, window, select=None, max_rel_err=0.25, overrides=None):
    """GEVP energies of a correlator matrix: C_bins (nbins, Nt, m, m), optional orbital selection.

    The GEVP vectors come from the mean (t0, td); each jackknife sample is projected on them and its
    diagonal correlators fitted with one exponential. The fit window of state n is overrides[n] if given,
    otherwise `window` cut where the relative error of the state's correlator exceeds max_rel_err
    (signal_window). Returns dict with E, dE and the windows (per state), the projected mean correlators
    and their errors (Nt, nstates), the effective energies with errors (nstates, Nt-1), and the vectors. E_jk
    (nstates, nbins) are the jackknife samples of E: errors of combinations of fits on the same bins (e.g. addition +
    removal energy) are jk_error of the combined samples."""
    if select is not None:
        if len(select) == 0:
            return None
        C_bins = C_bins[:, :, select][:, :, :, select]
    mean = C_bins.mean(axis=0)
    v = gevp_vectors(mean, t0, td)
    proj = gevp_project(C_bins, v)                       # (nbins, Nt, nstates)
    jk = jackknife(proj)
    cm, ce = gevp_project(mean, v), jk_error(jk)
    ns = v.shape[1]
    windows = [(overrides or {}).get(n) or signal_window(cm[:, n], ce[:, n], window, max_rel_err) for n in range(ns)]
    E, dE, E_jk = np.full(ns, np.nan), np.full(ns, np.nan), np.full((ns, len(jk)), np.nan)
    for n, w in enumerate(windows):
        if w is None:
            continue
        E[n] = fit_exp(cm[:, n], ce[:, n], delta, w)[0]
        E_jk[n] = [fit_exp(s[:, n], ce[:, n], delta, w)[0] for s in jk]
        dE[n] = jk_error(E_jk[n])
    return dict(E=E, dE=dE, E_jk=E_jk, windows=windows, corr=cm, corr_err=ce, vectors=v,
                Eeff=effective_energy(cm.T, delta), Eeff_err=jk_error(effective_energy(np.swapaxes(jk, 1, 2), delta)))


# ----------------------------------------------------------------------------------------------
# equal-time observables
# ----------------------------------------------------------------------------------------------

def equaltime_observables(G, ss, qq, sublattice=None):
    """per-bin derived observables from the binned equal-time data (nbins, Nx, Nx) -> dict of (nbins, ...)

    n_x = <n_up + n_down>, Q = sum_x <q_x>, S2 = <S_total^2> = 3/4 sum_xy <s_x s_y>, m2_x = <s_x^2>
    (local moment), d_x = <n_up n_down> = (n_x - m2_x) / 2; with a sublattice: the staggered spin and
    charge structure factors S_AF = 1/Nx sum_xy e_x e_y <s_x s_y>, S_CDW = 1/Nx sum_xy e_x e_y <q_x q_y>
    (e = +-1 the sublattice sign)."""
    Nx = G.shape[-1]
    n = 2 * (1 - np.diagonal(G, axis1=-2, axis2=-1))
    m2 = np.diagonal(ss, axis1=-2, axis2=-1)
    out = dict(n=n, Q=(n - 1).sum(axis=-1), S2=0.75 * ss.sum(axis=(-2, -1)), m2=m2, d=(n - m2) / 2,
               ss=ss, qq=qq)
    if sublattice is not None:
        e = np.asarray(sublattice)
        out["S_AF"] = np.einsum("x,...xy,y->...", e, ss, e) / Nx
        out["S_CDW"] = np.einsum("x,...xy,y->...", e, qq, e) / Nx
    return out


def distance_shells(positions, decimals=3):
    """distance of every site pair and the sorted distinct distances (shells)"""
    p = np.asarray(positions, float)
    r = np.round(np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1), decimals)
    return r, np.unique(r)


def shell_average(M, r, shells):
    """average of M[..., x, y] over the site pairs of each distance shell -> (..., nshells)"""
    return np.stack([M[..., r == d].mean(axis=-1) for d in shells], axis=-1)


# ----------------------------------------------------------------------------------------------
# two-body correlators (stage 2, ppp_reduce2.py)
# ----------------------------------------------------------------------------------------------

class TwoBodyChain:
    """One stage-2 file: exciton (connected, disconnected, expectation) and pp correlators per sector.

    tau = 0: files with the attribute contact_terms (stage-2 VERSION >= 2) store the operator-ordered equal-time
    values. Older files lack the contact term delta_{v_i v_j} G(s, s)_{c_i c_j} of the exciton X(0); with
    `onebody_path` (the stage-1 file of the same chain: same orbitals, sources and configurations) it is added
    from that file's onebody/<class>/forward at t = 0, bin by bin. t0_valid tells whether X(0) is right."""

    def __init__(self, path, discard=0, onebody_path=None):
        self.path = path
        self.tag = os.path.splitext(os.path.basename(path))[0]
        m = RUN_RE.match(self.tag)
        self.run = m.group("run") if m else self.tag
        with h5py.File(path, "r") as f:
            a = f.attrs
            self.Nt, self.delta, self.bin = int(a["Nt"]), float(a["delta"]), int(a["bin"])
            self.window_energy = float(a["window_energy"])
            self.contact_terms = bool(a.get("contact_terms", 0))
            self.sources = np.array(a["sources"])
            self.U = f["orbitals/U"][()]
            self.eps, self.partner = f["orbitals/eps"][()], f["orbitals/partner"][()]
            names = [s.decode() for s in f["orbitals/class_names"][()]]
            self.orbital_class = np.array([names[c] for c in f["orbitals/class"][()]])
            self.pairs = {(ch, s): f[f"{ch}/{s}/pairs"][()] for ch in ("exciton", "pp_singlet", "pp_triplet")
                          if ch in f for s in f[ch]}
            self.first_id = f["config/first_id"][()]
            self.has_weights = "weights" in f
            self.bridge = (float(a["bridge_theta"]), bridge_slice(a["bridge_slice"])) if int(a.get("bridge", 0)) else None
        self.skip = -(-int(discard) // self.bin)            # bins dropped at the start (ceil)
        self.nbins = len(self.first_id) - self.skip
        self.onebody_path = None if self.contact_terms else onebody_path
        if self.onebody_path is not None:
            self._check_onebody()
        self.t0_valid = self.contact_terms or self.onebody_path is not None

    def _check_onebody(self):
        """the stage-1 file must have the same orbitals, sources and configurations, in bins that divide ours"""
        with h5py.File(self.onebody_path, "r") as f:
            b1 = int(f.attrs.get("bin", 1))
            ids = f["config/id"][()]
            why = None
            if not np.allclose(f["orbitals/U"][()], self.U, atol=1e-12):
                why = "other orbitals"
            elif not np.array_equal(np.array(f.attrs["sources"]), self.sources):
                why = "other source times"
            elif self.bin % b1:
                why = f"its bins of {b1} do not divide the {self.bin} configurations per stage-2 bin"
            elif (int(f.attrs.get("n_bins", f.attrs["n_configs"])) * b1 < len(self.first_id) * self.bin
                  or not np.array_equal(ids[::self.bin][:len(self.first_id)], self.first_id)):
                why = "other configurations"
            else:
                stored = set(int(o) for c in f["onebody"] for o in f[f"onebody/{c}/orbitals"][()])
                needed = set(int(o) for (ch, _), p in self.pairs.items() if ch == "exciton" for o in p[:, 0])
                if not needed <= stored:
                    why = f"orbitals {sorted(needed - stored)} are not stored (stage-1 --orbitals)"
        if why:
            raise ValueError(f"{self.tag}: stage-1 file {self.onebody_path} cannot supply the t = 0 contact term: {why}")
        self.onebody_bin = b1

    def rebin(self, binsize):
        """binsize (configurations) in units of the stored bins; it must be a multiple of the file's bin"""
        if binsize % self.bin:
            raise ValueError(f"{self.tag}: bin size {binsize} is not a multiple of the {self.bin} configurations "
                             f"per bin of the stage-2 file")
        return binsize // self.bin

    def _read(self, node, rebin, t=None):
        with h5py.File(self.path, "r") as f:
            return _binned_dataset(f[node], rebin, self.skip, t)

    def weights(self, rebin=1):
        """bin averages of the bridge-link weight, (nbins,); ones without the bridge link"""
        return self._read("weights", rebin) if self.has_weights else np.ones(self.nbins // rebin)

    def exciton(self, sector, rebin=1, t=None):
        """binned (connected X, disconnected D, expectation (2, n)) of an exciton sector (complex), as stored (with
        the bridge link: bins of weight * O; exciton_bins forms the ratios); with t, X and D at that time slice
        only. X(0) includes the contact term whenever t0_valid."""
        X = self._read(f"exciton/{sector}/connected", rebin, t)
        if self.onebody_path is not None and (t is None or t == 0):
            X, K = X.astype(complex), self.exciton_contact(sector, rebin)
            if t is None:
                X[:, 0] += K
            else:
                X += K
        return X, self._read(f"exciton/{sector}/disconnected", rebin, t), self._read(f"exciton/{sector}/expectation", rebin)

    def exciton_contact(self, sector, rebin=1):
        """(nbins, n, n) t = 0 contact term delta_{v_i v_j} G(s, s)_{c_i c_j} of X from the stage-1 file, binned as
        X. Within a sector, v_i = v_j puts c_i and c_j in one symmetry class, whose block stage 1 stores."""
        pairs = self.pairs[("exciton", sector)]
        c, v = pairs[:, 0], pairs[:, 1]
        r1 = rebin * self.bin // self.onebody_bin                     # stage-1 bins per bin here
        nb = self.nbins // rebin
        out = np.zeros((nb, len(pairs), len(pairs)), complex)
        with h5py.File(self.onebody_path, "r") as f:
            for cls in sorted(set(self.orbital_class[c])):
                orbs = list(f[f"onebody/{cls}/orbitals"][()])
                F0 = _binned_dataset(f[f"onebody/{cls}/forward"], r1, self.skip * self.bin // self.onebody_bin, t=0)[:nb]
                for i in np.nonzero(self.orbital_class[c] == cls)[0]:
                    for j in np.nonzero(v == v[i])[0]:
                        out[:, i, j] = F0[:, orbs.index(c[i]), orbs.index(c[j])]
        return out

    def pp(self, kind, sector, rebin=1, t=None):
        return self._read(f"{kind}/{sector}/correlator", rebin, t)


def load_two_body(data_dir, order=None, discard=0, onebody_dir=None):
    """{run: [TwoBodyChain]} for the stage-2 files in data_dir (same naming as stage 1; a directory or a list).
    Files without the t = 0 contact term take it from the stage-1 file of the same name in onebody_dir (a
    directory or a list), if there is one."""
    found = find_runs(data_dir)
    names = [n for n in (order or []) if n in found] + sorted(n for n in found if n not in (order or []))
    disc = discard if isinstance(discard, dict) else {n: discard for n in names}

    def partner(p):
        for d in (_dirs(onebody_dir) if onebody_dir else []):
            q = os.path.join(os.path.expanduser(d), os.path.basename(p))
            if os.path.exists(q):
                return q
        return None
    return {n: [TwoBodyChain(p, disc.get(n, 0), partner(p)) for p in found[n]] for n in names}


def parity_transform(pairs, partner, channel):
    """rows = operator combinations of definite particle-hole parity C (spin-symmetric conjugation, = (-1)^I in the
    Hubbard model): pair i = (c, v), partner pair i' = (partner(v), partner(c)), combinations (O_i + s O_i')/sqrt(2);
    C = -s for the singlet, +s for the triplet (a self-partner pair, v = partner(c): C = -1 singlet, +1 triplet).
    Returns {+1: M_plus, -1: M_minus} (each (n_C, n)), and a label per row."""
    index = {(int(c), int(v)): i for i, (c, v) in enumerate(pairs)}
    rows, labels, done = {+1: [], -1: []}, {+1: [], -1: []}, set()
    n = len(pairs)
    sgn_C = (lambda s: -s) if channel == "singlet" else (lambda s: s)        # noqa: E731
    for i, (c, v) in enumerate(pairs):
        if i in done:
            continue
        j = index[(int(partner[v]), int(partner[c]))]
        done |= {i, j}
        if j == i:
            r = np.zeros(n); r[i] = 1.0
            C = -1 if channel == "singlet" else +1
            rows[C].append(r); labels[C].append(f"({c},{v})")
            continue
        for s in (+1, -1):
            r = np.zeros(n); r[i], r[j] = 1 / np.sqrt(2), s / np.sqrt(2)
            rows[sgn_C(s)].append(r); labels[sgn_C(s)].append(f"({c},{v}){'+' if s > 0 else '-'}({pairs[j][0]},{pairs[j][1]})")
    return {C: np.array(rows[C]).reshape(-1, n) for C in (+1, -1)}, labels


def exciton_bins(chains, sector, channel, binsize, t=None):
    """binned exciton correlator matrices of a run (all chains): triplet = X, singlet = X + 2 (D - <O><O^+>),
    with the ensemble averages <O>, <O^+> (vacuum subtraction; zero in expectation outside the vacuum sector).
    Real symmetric part; returns (nbins, Nt, n, n), or (nbins, n, n) at time slice t."""
    parts = [c.exciton(sector, c.rebin(binsize), t) for c in chains]
    w = np.concatenate([c.weights(c.rebin(binsize)) for c in chains])
    X = reweight(np.concatenate([p[0] for p in parts]), w)
    if channel == "triplet":
        C = X
    else:
        D = reweight(np.concatenate([p[1] for p in parts]), w)
        ex = reweight(np.concatenate([p[2] for p in parts]), w).mean(axis=0)
        C = X + 2 * (D - np.outer(ex[0], ex[1]))
    C = np.real(C)
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def pp_bins(chains, kind, sector, binsize, t=None):
    w = np.concatenate([c.weights(c.rebin(binsize)) for c in chains])
    C = np.real(reweight(np.concatenate([c.pp(kind, sector, c.rebin(binsize), t) for c in chains]), w))
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def operator_subset(sizes, nops=None, select=()):
    """operator subsets per sector for WickChain(operators=...): sizes {sector: number of operators in the file};
    nops: the first nops operators of every sector (ppp_opset orders them by their non-interacting energy, so the
    matrices of a set built with --nmax n are exactly the leading n x n block of one built with a larger --nmax);
    select: strings "SECTOR=SPEC", SPEC comma-separated indices or ranges a-b (inclusive), e.g. "q0_2S0_2M0_p++_C+=0-3,5";
    they override nops for their sector. Returns {sector: index array} for the sectors that are cut."""
    out = {}
    if nops is not None:
        if nops < 1:
            raise ValueError(f"nops must be >= 1, not {nops}")
        out = {s: np.arange(min(nops, n)) for s, n in sizes.items() if n > nops}
    for item in select:
        sector, sep, spec = item.partition("=")
        if not sep or sector not in sizes:
            raise ValueError(f"select {item!r}: expected SECTOR=SPEC with SECTOR one of the sectors")
        idx = []
        for part in spec.split(","):
            a, dash, b = part.strip().partition("-")
            idx += list(range(int(a), int(b) + 1)) if dash else [int(a)]
        if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= sizes[sector]:
            raise ValueError(f"select {item!r}: indices must be distinct and in 0..{sizes[sector] - 1}")
        out[sector] = np.array(idx)
    return out


class WickChain:
    """One file of ppp_reduce_wick.py: full correlator matrices (bins of weight * value) and one-point functions of
    the operator sectors of an operator set (ppp_wickn). operators: {sector: index array} (operator_subset) reads
    only those operators of a sector (rows and columns of the correlator matrices, entries of the one-point
    functions, labels), so the operator set can be chosen in the analysis from a file reduced with a larger one."""

    def __init__(self, path, discard=0, disconnected="sources", operators=None):
        if disconnected not in ("sources", "slices"):
            raise ValueError(f"disconnected must be 'sources' or 'slices', not {disconnected!r}")
        self.path = path
        self.disconnected = disconnected
        self.tag = os.path.splitext(os.path.basename(path))[0]
        m = RUN_RE.match(self.tag)
        self.run = m.group("run") if m else self.tag
        with h5py.File(path, "r") as f:
            a = f.attrs
            if str(a.get("stage", "")) != "wick":
                raise ValueError(f"{path} is not a ppp_reduce_wick.py file")
            self.Nt, self.delta, self.bin = int(a["Nt"]), float(a["delta"]), int(a["bin"])
            self.sources, self.m = np.array(a["sources"]), int(a["m"])
            self.first_id = f["config/first_id"][()]
            self.sectors = {s: dict(labels=[x.decode() if isinstance(x, bytes) else str(x) for x in g["labels"][()]],
                                    **{k: g[k][()] for k in ("charge", "twoS", "twoM")})
                            for s, g in f["sectors"].items()}
        self.skip = -(-int(discard) // self.bin)
        self.nbins = len(self.first_id) - self.skip
        self.operators = {}
        for s, idx in (operators or {}).items():
            if s not in self.sectors:
                continue                     # the file holds only some sectors (ppp_reduce_wick.py --sectors)
            idx = np.asarray(idx, int)
            n = len(self.sectors[s]["labels"])
            if idx.ndim != 1 or not len(idx) or idx.min() < 0 or idx.max() >= n:
                raise ValueError(f"{path}: operators of {s} must be indices in 0..{n - 1}")
            self.operators[s] = idx
            self.sectors[s]["labels"] = [self.sectors[s]["labels"][i] for i in idx]

    def rebin(self, binsize):
        if binsize % self.bin:
            raise ValueError(f"{self.tag}: bin size {binsize} is not a multiple of the {self.bin} configurations per bin")
        return binsize // self.bin

    def _read(self, node, rebin, t=None):
        with h5py.File(self.path, "r") as f:
            return _binned_dataset(f[node], rebin, self.skip, t)

    def weights(self, rebin=1):
        return self._read("weights", rebin)

    def correlator(self, sector, rebin=1, t=None):
        """bins of weight * <O_i(tau) O_j^+>, (nbins, Nt, n, n) complex (with t: (nbins, n, n)).
        disconnected = "sources" (default): the fully disconnected part is the source-slice estimate, i.e. the full
        Wick contraction per source. Files written with the all-slice estimate (ppp_reduce_wick.py --disconnected
        slices) store the shift to it, which is subtracted here. "slices" keeps the shift: same mean, but on
        bridge-link ensembles infinite variance for multi-field operators (configurations near a zero of the
        determinant; see ppp_reduce_wick.py)."""
        C = self._read(f"sectors/{sector}/correlator", rebin, t)
        node = f"sectors/{sector}/disconnected_shift"
        if self.disconnected == "sources":
            with h5py.File(self.path, "r") as f:
                has_shift = node in f
            if has_shift:
                C = C - self._read(node, rebin, t)
        idx = self.operators.get(sector)
        return C if idx is None else C[..., idx, :][..., idx]

    def expectation(self, sector, rebin=1):
        """bins of weight * (<O_i>, <O_i^+>), (nbins, 2, n)"""
        E = self._read(f"sectors/{sector}/expectation", rebin)
        idx = self.operators.get(sector)
        return E if idx is None else E[..., idx]


def wick_bins(chains, sector, binsize, t=None, subtract_vacuum=False, real=True):
    """reweighted pseudo-bins of a sector's correlator matrix over the chains of a run, (nbins, Nt, n, n) (or
    (nbins, n, n) at time slice t). subtract_vacuum: subtract <O_i><O_j^+> (operators with the quantum numbers of the
    vacuum) per jackknife sample, C_(j) - <O_i>_(j) <O_j^+>_(j) with leave-one-out ratios, so that the fluctuation
    of the subtracted product and its correlation with C enter the errors (review R3, F2; until 2026-12-17 the
    product of the full-sample means was subtracted, which left both out). real: the real part, symmetrized
    (Hermitian operator bases at mu = 0). The symmetric part drops a real antisymmetric O(delta) piece (the split
    transfer matrix is not Hermitian; review R3, F3): energies are unaffected."""
    w = np.concatenate([c.weights(c.rebin(binsize)) for c in chains])
    num = np.concatenate([c.correlator(sector, c.rebin(binsize), t) for c in chains])
    if subtract_vacuum:
        rC = ratio_loo(num, w)
        rE = ratio_loo(np.concatenate([c.expectation(sector, c.rebin(binsize)) for c in chains]), w)
        outer = np.einsum("bi,bj->bij", rE[:, 0], rE[:, 1])
        C = pseudo_bins(rC - outer.reshape((len(w),) + (1,) * (rC.ndim - 3) + outer.shape[1:]))
    else:
        C = reweight(num, w)
    if real:
        C = np.real(C)
        C = 0.5 * (C + np.swapaxes(C, -1, -2))
    return C


def pair_energies(pairs, eps, channel):
    """non-interacting energies of the pair operators: exciton (c, v): eps_c - eps_v; pp (a, b): eps_a + eps_b"""
    p = np.asarray(pairs, int).reshape(-1, 2)
    return eps[p[:, 0]] - eps[p[:, 1]] if channel == "exciton" else eps[p[:, 0]] + eps[p[:, 1]]


def combination_energies(M, pair_e):
    """non-interacting energies of the rows of a combination matrix M (n_rows, n_pairs); the pairs combined in
    one row (a pair and its particle-hole partner) have the same energy"""
    M = np.asarray(M)
    return np.asarray(pair_e)[np.argmax(np.abs(M), axis=1)] if len(M) else np.zeros(0)


# ----------------------------------------------------------------------------------------------
# heavy tails
# ----------------------------------------------------------------------------------------------

def tail_stats(x, frac=0.02, kmin=20):
    """heavy-tail summary of the samples x (configurations or bins, 1d).

    dev = |x - median| / IQR (interquartile range). The tail exponent alpha of P(dev > y) ~ y^-alpha is the
    Hill estimate from the k = max(kmin, frac n) largest deviations: alpha < 2 means infinite variance (error
    estimates from the sample variance are then unreliable), alpha < 1 infinite mean. Consecutive samples of a
    Markov chain are correlated, so alpha is a rough estimate. Returns dict(n, k, alpha, max_dev, argmax)."""
    x = np.asarray(x, float)
    good = np.nonzero(np.isfinite(x))[0]
    n = len(good)
    out = dict(n=n, k=0, alpha=np.nan, max_dev=np.nan, argmax=-1)
    if n < 10:
        return out
    v = x[good]
    q75, q25 = np.percentile(v, [75, 25])
    if not q75 > q25:
        return out
    dev = np.abs(v - np.median(v)) / (q75 - q25)
    order = np.argsort(dev)[::-1]
    k = int(min(n - 1, max(kmin, frac * n)))
    top = dev[order[:k + 1]]
    out.update(k=k, max_dev=float(top[0]), argmax=int(good[order[0]]))
    if top[k] > 0:
        out["alpha"] = float(1 / np.mean(np.log(top[:k] / top[k])))
    return out


TAIL_TAUS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 48.0)


def wick_tail_profile(chains, sector, taus=None, alpha_min=2.0):
    """heavy tails of a sector's diagonal correlators C_ii(tau) over the chains of a run (WickChain), per Wick bin
    (one configuration per bin unless the files were reduced with --bin > 1: then the tails of bin averages).

    For every tau of the grid (default TAIL_TAUS up to beta/2, each on its nearest time slice) and operator i: the
    Hill exponent alpha (tail_stats) of the reweighted series u = reweighted_series(C_ii / w, w), whose fluctuations
    are those of the reweighted mean. The four-field correlators of the singlet-fission validation (V0) have
    alpha < 2 (infinite variance) beyond tau kappa ~ 2-3, where bin errors become unreliable (z^2 against exact up
    to 2.5-3); tau_tail locates that point for any lattice and operator set.

    Returns dict(taus (the grid on the time slices), alpha (len taus): median over the operators, alpha_min_op:
    the smallest over the operators, alpha_op (n, len taus), tau_tail: the largest grid tau such that the median
    alpha >= alpha_min at it and at every smaller grid tau (0 if already the first one fails; nan if alpha is
    undefined), t_tail: its time slice)."""
    c0 = chains[0]
    beta = c0.Nt * c0.delta
    grid = [x for x in (TAIL_TAUS if taus is None else taus) if 0 < x <= beta / 2 + 1e-9]
    ts = sorted({int(round(x / c0.delta)) for x in grid} - {0})
    w = np.concatenate([c.weights() for c in chains])
    if not np.iscomplexobj(w) or not np.any(np.imag(w)):
        w = np.real(w)
    alpha = None
    for k, t in enumerate(ts):
        X = np.concatenate([c.correlator(sector, 1, t) for c in chains])            # (nbins, n, n)
        if alpha is None:
            alpha = np.full((X.shape[-1], len(ts)), np.nan)
        for i in range(X.shape[-1]):
            u = reweighted_series(np.real(X[:, i, i] / w), w)     # mu != 0: the real part per configuration
            alpha[i, k] = tail_stats(u)["alpha"]
    med = np.nanmedian(alpha, axis=0) if alpha is not None and np.isfinite(alpha).any() else np.full(len(ts), np.nan)
    taus_on = np.array(ts) * c0.delta
    if not np.isfinite(med).any():
        tau_tail, t_tail = np.nan, -1
    else:
        ok = np.cumprod(np.nan_to_num(med, nan=0.0) >= alpha_min).astype(bool)
        tau_tail = float(taus_on[ok][-1]) if ok.any() else 0.0
        t_tail = int(ts[np.count_nonzero(ok) - 1]) if ok.any() else 0
    return dict(taus=taus_on, alpha=med, alpha_min_op=np.nanmin(alpha, axis=0) if alpha is not None else med,
                alpha_op=alpha, tau_tail=tau_tail, t_tail=t_tail, per=c0.bin)


def tail_note(profile):
    """one line about a wick_tail_profile: tau_tail and the median alpha on the grid"""
    if not np.isfinite(profile["tau_tail"]):
        return "tails: alpha undefined"
    per = "configuration" if profile["per"] == 1 else f"bin of {profile['per']}"
    grid = ", ".join(f"{a:.2f}" for a in profile["alpha"])
    return (f"tails: median alpha >= 2 up to tau = {profile['tau_tail']:g} (Hill alpha per {per} at tau = "
            f"{', '.join(f'{x:g}' for x in profile['taus'])}: {grid})")


def clip_window(window, t_tail):
    """fit window (time slices) ended at the tail limit t_tail; None if fewer than 3 slices remain"""
    if window is None:
        return None
    a, b = window[0], min(window[1], t_tail)
    return (a, b) if b - a >= 2 else None


def tail_curve(x):
    """(y, P(dev >= y)) for dev = |x - median| / IQR, sorted by increasing y (for a log-log survival plot)"""
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    q75, q25 = np.percentile(v, [75, 25])
    dev = np.sort(np.abs(v - np.median(v)) / max(q75 - q25, np.finfo(float).tiny))
    return dev, 1.0 - np.arange(len(dev)) / len(dev)


# ----------------------------------------------------------------------------------------------
# figures shared by the one- and two-body parts of the notebook
# ----------------------------------------------------------------------------------------------

SYMMETRY_ORDER = ["++", "+-", "-+", "--"]


def sym_label(s):
    """symmetry class or sector for figure text: '--' -> '− −' (two hyphens print as one dash)"""
    return " ".join("−" if ch == "-" else ch for ch in str(s))


def _slots(levels, tol):
    """side-by-side slots for levels closer than tol: levels = [(E, sym, key)] -> {index: (slot, cluster size)}"""
    order = sorted(range(len(levels)), key=lambda i: levels[i][0])
    out, cluster = {}, []

    def flush():
        cl = sorted(cluster, key=lambda i: (SYMMETRY_ORDER.index(levels[i][1]) if levels[i][1] in SYMMETRY_ORDER
                                            else 9, levels[i][0]))
        for s, i in enumerate(cl):
            out[i] = (s, len(cl))

    for i in order:
        if cluster and levels[i][0] - levels[cluster[0]][0] > tol:
            flush()
            cluster = []
        cluster.append(i)
    if cluster:
        flush()
    return out


def level_diagram(ax, groups, colors, tol=0.05, width=1.0, gap=0.7, spacing=1.0):
    """correlation diagram: for every group a column of non-interacting levels (left) and one of interacting levels
    (right), with dashed lines joining the levels with the same key.

    groups: list of (title, free, interacting); free = [(E, sym, key)], interacting = [(E, dE, sym, key)];
    colors: {sym: colour}. Levels closer than tol are drawn side by side. Returns the column centres."""
    from matplotlib.patches import Rectangle
    centres, x0 = [], 0.0
    pad = 0.06 * width
    for title, free, inter in groups:
        xf, xi = x0, x0 + width + gap
        ends = {}
        for col, (xc, levels) in enumerate(((xf, [(E, s, k) for E, s, k in free]),
                                            (xi, [(E, s, k) for E, dE, s, k in inter]))):
            slots = _slots(levels, tol)
            for i, (E, sym, key) in enumerate(levels):
                s, m = slots[i]
                a, b = xc + s * width / m + pad / 2, xc + (s + 1) * width / m - pad / 2
                c = colors.get(sym, "#5c5c57")
                ax.plot([a, b], [E, E], color=c, lw=2.0, solid_capstyle="butt")
                if col == 1:
                    dE = inter[i][1]
                    if np.isfinite(dE) and dE > 0:
                        ax.add_patch(Rectangle((a, E - dE), b - a, 2 * dE, color=c, alpha=0.22, lw=0))
                ends.setdefault(key, {})[col] = (b if col == 0 else a, E, c)
        for key, e in ends.items():
            if 0 in e and 1 in e:
                (xa, Ea, c), (xb, Eb, _) = e[0], e[1]
                ax.plot([xa, xb], [Ea, Eb], color=c, lw=0.7, ls=(0, (3, 2)), alpha=0.7)
        centres.append((xf + width / 2, xi + width / 2, title))
        x0 = xi + width + spacing
    ax.set_xlim(-0.3, x0 - spacing + 0.3)
    ax.set_xticks([c for a, b, _ in centres for c in (a, b)])
    ax.set_xticklabels(["free", "interacting"] * len(centres), fontsize=7)
    ax.grid(axis="x", visible=False)
    for a, b, title in centres:
        ax.text((a + b) / 2, 1.01, title, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
    return centres


def correlator_grid(series, labels, delta, title, free=None, ylabel="C", max_ops=None, panel=1.9, ylim=None):
    """matrix of correlators C_ij(tau) on a log scale, one panel per (i, j).

    series: [(name, colour, mean (Nt, n, n), error (Nt, n, n))], or with a fifth entry, the delta of that series
    (runs at different Nt in one figure; otherwise `delta`); the absolute value of the (real) mean is shown,
    filled markers where it is positive and open markers where it is negative, and only time slices where the error
    is smaller than the absolute value; free: optional (Nt, n, n), or (array, its delta), shown as a dashed grey
    line; max_ops: show
    only the first max_ops operators. All panels share one y range, set by the data shown: from half the smallest
    value shown (the statistical resolution, since a value is shown only when it exceeds its error, which falls
    like 1/sqrt(number of measurements)) to twice the largest value plus error; the non-interacting line and the
    lower ends of error bars are clipped there. ylim = (low, high) overrides it. Returns the figure."""
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    n = len(labels) if max_ops is None else min(len(labels), max_ops)
    width = max(4.2, panel * n + 0.8)
    fig, axes = plt.subplots(n, n, figsize=(width, max(2.8, panel * 0.8 * n + 1.2)),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    series = [tuple(s) if len(s) == 5 else (*s, delta) for s in series]
    if free is not None and isinstance(free, tuple):
        free, free_delta = free
    else:
        free_delta = delta
    lo, hi = np.inf, 0.0
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if free is not None:
                f = np.abs(free[:, i, j])
                ok = f > 1e-12 * np.abs(free).max()             # smaller: round-off of the stored M^-1
                if ok.any():
                    ax.plot((np.arange(len(f)) * free_delta)[ok], f[ok], color="#8a8a85", lw=0.8, ls="--")
            for name, c, m, e, dlt in series:
                tau = np.arange(m.shape[0]) * dlt
                y, s = np.real(m[:, i, j]), np.real(e[:, i, j])
                ok = np.isfinite(y) & (s < np.abs(y))
                if ok.any():
                    lo, hi = min(lo, np.abs(y[ok]).min()), max(hi, (np.abs(y[ok]) + s[ok]).max())
                for mask, face in ((ok & (y > 0), c), (ok & (y < 0), "none")):
                    if mask.any():
                        ax.errorbar(tau[mask], np.abs(y[mask]), s[mask], fmt="o", ms=2.2, lw=0.6, color=c, mfc=face,
                                    mew=0.6)
            ax.set_yscale("log")
            ax.set_title(f"{i},{j}", fontsize=7, pad=2)
            ax.tick_params(labelsize=7)
            if i == n - 1:
                ax.set_xlabel(r"$\tau$", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"$|{ylabel}_{{ij}}(\\tau)|$", fontsize=8)
    if ylim is not None:
        axes[0, 0].set_ylim(*ylim)
    elif np.isfinite(lo) and hi > 0:
        axes[0, 0].set_ylim(0.5 * lo, 2 * hi)                 # shared by all panels
    handles = [Line2D([], [], color=c, marker="o", ls="none", ms=4, label=name) for name, c, *_ in series]
    handles.append(Line2D([], [], color="#5c5c57", marker="o", mfc="none", ls="none", ms=4, label="negative value"))
    if free is not None:
        handles.append(Line2D([], [], color="#8a8a85", ls="--", label="non-interacting"))
    fig.suptitle(textwrap.fill(title, int(13 * width)), x=0.01, ha="left", fontsize=9)
    try:
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7)
    except ValueError:                                     # matplotlib < 3.7
        axes[0, -1].legend(handles=handles, fontsize=6)
    return fig

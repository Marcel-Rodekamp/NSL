#!/usr/bin/env python3
"""End-to-end check of the multi-fermion pipeline against exact diagonalization at the same delta (small lattices).

    python ppp_edcheck.py run.yml --ops ops.h5 [--wick wick/run_c*.h5] [--ed ed.h5 | --ed-wick ED.h5] [--binsize B] [--tol TOL]
                          [--t0 0.5] [--td 1.0] [--window 0.5 3.0] [--tails warn|clip|off] [--sectors ...]
                          [-o report.txt]

Input: the operator set (ppp_opset.py) and the ppp_reduce_wick.py files of the chains of one run (the same yml
physics, any seeds). The exact correlators of the same operators, Tr[W^(Nt-tau) O_i W^tau O_j^+]/Tr W^Nt with
W = e^{delta K} e^{-delta H_V} (ppp_ed.multifermion_correlators), have no Trotter error relative to the HMC data;
they are computed once and cached in --ed (default: <ops>_ed.h5, recomputed when the yml or the set differ).
--ed-wick: the exact reference from a ppp_ed_wick.py file of the same yml and set instead (larger lattices, up to about
14 sites; charged sectors: its --spectrum gives the levels of the sectors they reach).
Sectors with complex operators or a complex window (ppp_opset --symmetry: definite momentum) are compared on the
Hermitian part of the correlators, real and imaginary parts separately, and their GEVP is Hermitian.

Checks, per sector (the vacuum channel with <O_i><O_j^+> subtracted, as ppp_analysis.wick_bins does):
  1. correlators: z = (HMC - exact) / error for every element i <= j and every tau (real part, symmetrized, as
     wick_bins); reported as mean z^2 (about 1 if the errors are right; tau slices are correlated, so its spread
     is larger than for independent data) and max |z|
  2. GEVP energies: ppp_analysis.state_energies on the HMC bins, against the exact correlators projected on the same
     GEVP vectors and fitted in the same windows (pass: |difference| <= 2 sigma per state). Also shown: the exact
     GEVP (its own vectors; the HMC vectors come from the noisy mean and are held fixed in the jackknife, so their
     noise, which mixes lower states into excited ones, is not in sigma) and the exact lattice gaps of the states the
     channel reaches from the ground state (ppp_ed), with their weights
  3. null sectors (ppp_opset --null-test): the block between C = - excitons and C = + triplet pairs is zero exactly.
     On every configuration it is purely imaginary (C maps phi -> -phi, which at mu = 0 conjugates the propagators),
     so the real part kept by wick_bins is zero identically and tests nothing; the test is the imaginary part, whose
     average vanishes only if the ensemble is symmetric under phi -> -phi. Reported: mean z^2 and max |z| of the
     imaginary part, the largest real part (rounding level), and the exact block
  4. tails (ppp_analysis.wick_tail_profile): the Hill exponent alpha of the diagonal correlators per configuration
     and tau_tail, up to which alpha >= 2. Beyond it the bin errors are unreliable; --tails warn (default) marks
     the states whose fit window reaches beyond tau_tail ("beyond tails"), clip ends the windows there, off skips it.
Thermal truncation (--tol): default ed_default_tol(beta), 1e-12 up to beta kappa = 8 and smaller above.
Times (t0, td, window) are imaginary times tau in units of 1/kappa.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_analysis as pa  # noqa: E402
import ppp_ed  # noqa: E402
import ppp_wickn as wn  # noqa: E402


def _digest(*paths_or_text):
    h = hashlib.sha1()
    for x in paths_or_text:
        h.update(x if isinstance(x, bytes) else str(x).encode())
    return h.hexdigest()


def _set_digest(path):
    sectors, m, V = wn.load_operator_set(path)
    parts = [repr(m), np.round(np.asarray(V), 12).tobytes() if V is not None else b""]
    for name in sorted(sectors):
        labels, ops, _ = sectors[name]
        parts.append(name.encode())
        for op in ops:
            parts.append(repr(sorted((f, round(c.real, 12), round(c.imag, 12)) for c, f in op.terms)).encode())
    return _digest(*parts)


def exact_reference(yml, ops_path, ed_path, sectors=None, tol=1e-12, verbose=True):
    """{sector: dict(C (n, n, Nt), ex (2, n), levels [(E, weight)])}, cached in ed_path"""
    sysyml = yml["system"]
    physics = yaml.safe_dump({k: v for k, v in sysyml.items() if k not in ("name",)}) + yaml.safe_dump(yml["PPP"])
    key = _digest(physics, _set_digest(ops_path), tol)
    all_sectors, m, Vw = wn.load_operator_set(ops_path)
    want = sorted(sectors or all_sectors)
    out = {}
    if os.path.exists(ed_path):
        with h5py.File(ed_path, "r") as f:
            if f.attrs.get("key") == key:
                for s in want:
                    if f"sectors/{s}" in f:
                        g = f[f"sectors/{s}"]
                        out[s] = dict(C=g["C"][()], ex=g["ex"][()],
                                      levels=[(float(e), complex(w)) for e, w in zip(g["levels_E"][()], g["levels_w"][()])])
    missing = [s for s in want if s not in out]
    if missing:
        if float(sysyml.get("mu", 0.0)) != 0.0:
            raise SystemExit("ppp_edcheck: the exact reference needs mu = 0")
        K, V = ppp_ed.hopping_matrix(sysyml), ppp_ed.interaction_matrix(yml)
        model = ppp_ed.PPP(K, V, float(sysyml["beta"]), int(sysyml["Nt"]))
        t0 = time.time()
        spec = ppp_ed.Spectrum(model, tol=tol, verbose=verbose)
        if verbose:
            print(f"# spectrum: {time.time() - t0:.0f}s, {sum(len(k) for k in spec.thermal.values())} thermal states "
                  f"in {len(spec.thermal)} sectors, ground sector {spec.ground}", flush=True)
        fock = ppp_ed.WindowFock(model, Vw)
        mode = "a" if os.path.exists(ed_path) else "w"
        with h5py.File(ed_path, mode) as f:
            if f.attrs.get("key") != key:
                for k in list(f.keys()):
                    del f[k]
                f.attrs["key"] = key
            f.attrs.update(ops=os.path.abspath(ops_path), tol=tol, ll0=spec.ll0, Z=spec.Z)
            for s in missing:
                t1 = time.time()
                C, ex, levels = ppp_ed.multifermion_correlators(spec, fock, all_sectors[s][1])
                out[s] = dict(C=C, ex=ex, levels=[(E, w) for E, w, _ in levels])
                g = f.require_group(f"sectors/{s}")
                for k, v in (("C", C), ("ex", ex), ("levels_E", np.array([E for E, _, _ in levels])),
                             ("levels_w", np.array([w for _, w, _ in levels], complex))):
                    if k in g:
                        del g[k]
                    g[k] = v
                if verbose:
                    print(f"#   exact {s}: {time.time() - t1:.0f}s", flush=True)
    return out


def ed_default_tol(beta):
    """default thermal truncation of the exact reference: the pairs of states it drops add at most ~tol to a
    correlator, which must stay small against the smallest correlator, ~e^(-beta E / 2) at tau = beta/2. 1e-12
    suffices up to beta kappa = 8; above, 1e-12 e^(-4 (beta - 8)), which gives the 1e-40 that was checked to be
    converged at beta kappa = 24 (V0 of the singlet-fission validation; 1e-12 is wrong there beyond tau = beta/4)."""
    return 1e-12 * float(np.exp(-4.0 * max(0.0, float(beta) - 8.0)))


def sector_info(ops_path):
    """per sector: vacuum, C, labels, energies, blocks, and complex (complex coefficients or a complex window: the
    correlators are complex Hermitian, ppp_analysis.wick_bins(..., real="hermitian"))"""
    info = {}
    with h5py.File(ops_path, "r") as f:
        cwin = "window/eigenvectors" in f and np.max(np.abs(np.imag(f["window/eigenvectors"][()]))) > 1e-12
        for s, g in f["sectors"].items():
            ccoef = any(np.max(np.abs(np.imag(g[k]["coef"][()]))) > 1e-12 for k in g if k.startswith("op"))
            info[s] = dict(vacuum=int(g.attrs.get("vacuum", 0)), C=int(g.attrs.get("C", 0)),
                           labels=[x.decode() if isinstance(x, bytes) else str(x) for x in g["labels"][()]],
                           energies=g["energies"][()] if "energies" in g else None,
                           blocks=g["blocks"][()] if "blocks" in g else None, complex=bool(cwin or ccoef))
    return info


def bins_mode(info):
    """the `real` argument of ppp_analysis.wick_bins for a sector"""
    return "hermitian" if info.get("complex") else True


def _real_sym(C):
    C = np.real(C)
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def _herm(C):
    return 0.5 * (C + np.conj(np.swapaxes(C, -1, -2)))


def reference_from_ed_wick(path, names):
    """{sector: dict(C (n, n, Nt), ex (2, n), levels [(E, weight)])} from a ppp_ed_wick.py file: the correlators, and
    with its --spectrum the lattice gaps of the sector each set reaches, weighted as ppp_ed.multifermion_correlators
    (sum_i <0|O_i|n><n|O_i^+|0>; the 12 largest, by energy)"""
    out = {}
    with h5py.File(path, "r") as f:
        for s in names:
            if f"sectors/{s}" not in f:
                raise SystemExit(f"{path} has no sector {s} (another operator set?)")
            g = f[f"sectors/{s}"]
            C = np.moveaxis(g["correlator"][()], 0, 2)
            ex = g["expectation"][()] if "expectation" in g else np.zeros((2, C.shape[0]))
            levels = []
            if f"overlap/lattice/{s}" in f:
                ov = f[f"overlap/lattice/{s}"]
                sp = f["spectrum/lattice"]
                if "sector" in ov.attrs and "sector" in sp.attrs and tuple(ov.attrs["sector"]) != tuple(sp.attrs["sector"]):
                    sp = sp["sector_{}_{}".format(*ov.attrs["sector"])]
                E, w = sp["energy"][()], np.sum(ov["snk"][()] * ov["src"][()], axis=1)
                top = np.argsort(-np.abs(w))[:12]
                levels = sorted(((float(E[k]), complex(w[k])) for k in top), key=lambda x: x[0])
            out[s] = dict(C=C, ex=ex, levels=levels)
    return out


def check_sector(name, chains, ref, info, binsize, delta, t0, td, window, max_rel_err, tails="warn"):
    vac = bool(info["vacuum"])
    cplx = bool(info.get("complex"))
    bins = pa.wick_bins(chains, name, binsize, subtract_vacuum=vac, real=bins_mode(info))   # (nb, Nt, n, n)
    C_ed = ref["C"] - (np.einsum("i,j->ij", ref["ex"][0], ref["ex"][1])[:, :, None] if vac else 0)
    C_ed = (_herm if cplx else _real_sym)(np.moveaxis(C_ed, 2, 0))          # (Nt, n, n)
    if cplx:                                                               # real and imaginary parts as two sets
        bins = np.concatenate([bins.real, bins.imag], axis=-1)
        C_ed_cmp = np.concatenate([C_ed.real, C_ed.imag], axis=-1)
    mean, err = bins.mean(axis=0), pa.jk_error(pa.jackknife(bins))
    if cplx:
        n2 = mean.shape[-1] // 2
        z_all = ((mean - C_ed_cmp) / np.where(err > 0, err, np.inf))
        iu2, iu2s = np.triu_indices(n2), np.triu_indices(n2, 1)        # Im C_ii = 0: not compared
        z = np.concatenate([z_all[:, iu2[0], iu2[1]], z_all[:, iu2s[0], n2 + iu2s[1]]], axis=1)
        bins = pa.wick_bins(chains, name, binsize, subtract_vacuum=vac, real="hermitian")
    n = bins.shape[-1]
    iu = np.triu_indices(n)
    if info["blocks"] is not None:                       # the null block's real part is zero per configuration
        a = int(info["blocks"][0])
        keep = ~((iu[0] < a) & (iu[1] >= a))
        iu = (iu[0][keep], iu[1][keep])
    if not cplx:
        z = ((mean - C_ed) / np.where(err > 0, err, np.inf))[:, iu[0], iu[1]]
    res = dict(sector=name, n=n, nbins=len(bins), vacuum=vac, z2=float(np.mean(z ** 2)), zmax=float(np.max(np.abs(z))))
    if info["blocks"] is not None:                                          # null test: the off-diagonal block
        # Per configuration a C-odd x C-even correlator is purely imaginary (C maps phi -> -phi, at mu = 0 the complex
        # conjugate), so its real part, which `bins` keeps, is zero configuration by configuration. The statistical
        # test is the imaginary part: its average vanishes only if the ensemble is symmetric under phi -> -phi.
        a = int(info["blocks"][0])
        im = np.imag(pa.wick_bins(chains, name, binsize, real=False))
        blk = np.concatenate([im[:, :, :a, a:].reshape(len(im), im.shape[1], -1),
                              np.swapaxes(im[:, :, a:, :a], 2, 3).reshape(len(im), im.shape[1], -1)], axis=2)
        bm, be = blk.mean(axis=0), pa.jk_error(pa.jackknife(blk))
        zb = bm / np.where(be > 0, be, np.inf)
        res.update(null_z2=float(np.mean(zb ** 2)), null_zmax=float(np.max(np.abs(zb))),
                   null_real_max=float(np.max(np.abs(bins[:, :, :a, a:]))),
                   null_exact=float(np.max(np.abs(ref["C"][:a, a:]))))
        return res
    prof = pa.wick_tail_profile(chains, name) if tails != "off" else None
    st = pa.state_energies(bins, delta, t0, td, window, max_rel_err=max_rel_err)
    if prof is not None and tails == "clip" and np.isfinite(prof["tau_tail"]):
        st = pa.state_energies(bins, delta, t0, td, window, max_rel_err=max_rel_err,
                               overrides={k: pa.clip_window(w, prof["t_tail"]) or (0, 0)
                                          for k, w in enumerate(st["windows"])})
        st["windows"] = [None if w == (0, 0) else w for w in st["windows"]]
    v = pa.gevp_vectors(C_ed, t0, td)
    proj_ed = pa.gevp_project(C_ed, v)
    E_ed = np.array([pa.fit_exp(proj_ed[:, k], st["corr_err"][:, k] if w is not None else np.ones(len(proj_ed)),
                                delta, w)[0] if w is not None else np.nan
                     for k, w in enumerate(st["windows"])])
    proj_hv = pa.gevp_project(C_ed, st["vectors"])                         # exact data, the HMC's GEVP vectors
    E_hv = np.array([pa.fit_exp(proj_hv[:, k], st["corr_err"][:, k], delta, w)[0] if w is not None else np.nan
                     for k, w in enumerate(st["windows"])])
    res.update(E=st["E"].tolist(), dE=st["dE"].tolist(), windows=[list(w) if w else None for w in st["windows"]],
               E_ed=E_ed.tolist(), E_hv=E_hv.tolist(), levels=[(E, abs(w)) for E, w in ref["levels"]])
    if prof is not None:
        res.update(tails=dict(taus=prof["taus"].tolist(), alpha=prof["alpha"].tolist(), tau_tail=prof["tau_tail"],
                              t_tail=prof["t_tail"], per=prof["per"], note=pa.tail_note(prof)))
    return res


def report(results, delta):
    lines = []
    for r in results:
        head = f"{r['sector']:26s} n={r['n']:2d} bins={r['nbins']:4d}  correlators: mean z^2 = {r['z2']:.2f}, max |z| = {r['zmax']:.1f}"
        lines.append(head + ("  [vacuum subtracted]" if r["vacuum"] else ""))
        if "null_z2" in r:
            lines.append(f"    null block (C- excitons x C+ TT), imaginary part: mean z^2 = {r['null_z2']:.2f}, max |z| = "
                         f"{r['null_zmax']:.1f}; real part max |bin| = {r['null_real_max']:.1e} (zero per configuration);"
                         f" exact max |C| = {r['null_exact']:.1e}")
            continue
        tl = r.get("tails")
        if tl is not None:
            lines.append("    " + tl["note"])
        for k, (E, dE, Ee, Eh, w) in enumerate(zip(r["E"], r["dE"], r["E_ed"], r["E_hv"], r["windows"])):
            if w is None or not np.isfinite(E):
                continue
            pull = (E - Eh) / dE if dE > 0 else np.nan
            pull_ed = (E - Ee) / dE if dE > 0 else np.nan
            near = min(r["levels"], key=lambda x: abs(x[0] - E))[0] if r["levels"] else np.nan
            flag = "ok" if abs(pull) <= 2 else "DEVIATES"
            beyond = "  beyond tails" if tl is not None and np.isfinite(tl["tau_tail"]) and w[1] > tl["t_tail"] else ""
            lines.append(f"    state {k}: E_HMC = {E:.4f}({dE:.4f})  exact, same vectors {Eh:.4f}: pull {pull:+.1f} {flag:8s}"
                         f" exact GEVP {Ee:.4f} ({pull_ed:+.1f})  nearest gap {near:.4f}"
                         f"  (tau {w[0] * delta:g}-{w[1] * delta:g}){beyond}")
        if r["levels"]:
            lines.append("    exact lattice gaps reached from the ground state (E, weight): "
                         + ", ".join(f"{E:.4f} ({wt:.2f})" for E, wt in r["levels"][:8]))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("yml")
    p.add_argument("--ops", required=True)
    p.add_argument("--wick", nargs="*", default=[], help="ppp_reduce_wick.py files of the chains (none: only compute "
                   "and cache the exact reference)")
    p.add_argument("--ed", help="cache of the exact correlators (default: <ops>_ed.h5)")
    p.add_argument("--ed-wick", help="exact reference from this ppp_ed_wick.py file instead (larger lattices)")
    p.add_argument("--binsize", type=int, default=0, help="configurations per bin (default: n_configs / 200)")
    p.add_argument("--discard", type=int, default=0, help="configurations to drop at the start of every chain")
    p.add_argument("--t0", type=float, default=0.5)
    p.add_argument("--td", type=float, default=1.0)
    p.add_argument("--window", type=float, nargs=2, default=(0.5, 3.0))
    p.add_argument("--max-rel-err", type=float, default=0.25)
    p.add_argument("--tol", type=float, default=None,
                   help="thermal truncation of the exact reference (default: ed_default_tol(beta))")
    p.add_argument("--tails", choices=["warn", "clip", "off"], default="warn",
                   help="heavy-tail check: mark (warn) or end (clip) fit windows beyond tau_tail, or skip it (off)")
    p.add_argument("--sectors", nargs="+", default=None)
    p.add_argument("-o", "--output", help="report file (also <output>.json)")
    args = p.parse_args(argv)

    with open(args.yml) as fh:
        yml = yaml.safe_load(fh)
    info = sector_info(args.ops)
    names = [s for s in sorted(info) if args.sectors is None or s in args.sectors]
    tol = args.tol if args.tol is not None else ed_default_tol(yml["system"]["beta"])
    if args.ed_wick:
        ref = reference_from_ed_wick(args.ed_wick, names)
    else:
        ref = exact_reference(yml, args.ops, args.ed or os.path.splitext(args.ops)[0] + "_ed.h5", names, tol)
    if not args.wick:
        for s in names:
            print(f"{s:26s} exact lattice gaps (weight): "
                  + ", ".join(f"{E:.4f} ({abs(w):.2f})" for E, w in ref[s]["levels"][:6]))
        return 0
    chains = [pa.WickChain(w, discard=args.discard) for w in args.wick]
    delta = chains[0].delta
    nconf = sum(c.nbins * c.bin for c in chains)
    binsize = args.binsize or pa.default_binsize(chains)
    t0, td = pa.tau_slice(args.t0, delta, "t0"), pa.tau_slice(args.td, delta, "td")
    window = pa.tau_window(args.window, delta)
    results = [check_sector(s, chains, ref[s], info[s], binsize, delta, t0, td, window, args.max_rel_err, args.tails)
               for s in names]
    head = (f"# {yml['system']['name']}: beta = {yml['system']['beta']}, Nt = {yml['system']['Nt']}, delta = {delta:g};"
            f" {len(chains)} chains, {nconf} configurations, bins of {binsize}; GEVP t0 = {args.t0:g}, td = {args.td:g},"
            f" window {args.window[0]:g}-{args.window[1]:g} (tau in 1/kappa; energies E/kappa); ED tol {tol:.1e};"
            f" tails {args.tails}")
    text = head + "\n" + report(results, delta)
    print(text)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text + "\n")
        with open(os.path.splitext(args.output)[0] + ".json", "w") as fh:
            json.dump(dict(header=head, results=results), fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())

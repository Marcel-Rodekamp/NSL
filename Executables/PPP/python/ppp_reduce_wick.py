#!/usr/bin/env python3
"""Reduction with the general Wick engine: correlator matrices of multi-fermion operators of a measured ensemble.

    python ppp_reduce_wick.py chain.yml --ops opset.h5 [--h5 chain.h5] [--stage1 reduced.h5 | --weights w.npz]
                              [-o wick.h5] [--bin 1] [--max-configs N] [--sectors A,B] [--dressed]
                              [--all-time-sources] [--overwrite]

Input
  chain.yml, and its h5 file (fileIO: h5file) with window-projected propagators of every configuration, written by
  Executables/Hubbard/propagator with `measurements: type: eigenbasis` (possibly run on the stored fields):
      <name>/markovChain/<id>/propagator/eigenbasis/particle/invM[t,<s>], invM[<s>,t], invM[t,t]   (Nt, m, m)
  and the window in <name>/Meta/propagator/eigenbasis/eigenvectors. Only the particle species is read: in the
  charge basis the spin-down propagator equals it (ppp_wickn).
  --ops: an operator set (ppp_wickn.save_operator_set): sectors of operators on the same window. A set written in
  symmetry-adapted orbitals (adapted_basis U, from ppp_opset.py for windows with degenerate levels) gets the blocks
  rotated to those orbitals, U^+ G U, before the contractions.
  --stage1: the stage-1 file of the same chain (ppp_reduce.py or measure_PPP); required for complex-action runs
  unless --weights is given. Its per-configuration weights (ppp_analysis.config_weights: 1/Lambda, e^{-i Im S})
  multiply every value before binning, exactly as in stages 1 and 2.
  --weights: instead of --stage1, an npz file with the arrays `ids` and `weight` (real or complex) per configuration,
  e.g. 1/Lambda recomputed from the stored fields. Every reduced configuration must be listed.
  Without either, a bridge-link run (real action) gets 1/Lambda per configuration from the ensemble file, with the
  same Lambda as ppp_reduce.bridge_lambda (weight_source):
      "measured": from the site-basis diagonal diag(invM[t,t]) (Nt, Nx) of the equal-time propagator, written by
                  the eigenbasis measurement next to the blocks; any window (measured_bridge_weight)
      "window":   on a complete window (m = Nx) measured before that dataset existed, from the equal-time blocks,
                  G(t, t) = V E(t) V^+ (window_bridge_weight)
  A partial window measured before diag(invM[t,t]) existed: rerun the propagator measurement on the stored fields
  (it adds only that dataset and keeps the rest), or give --stage1 or --weights.
  --sectors: only these sectors of the set (comma-separated names).
  --dressed: also the correlators with source operators whose electrons and holes see the field of the source slice
  (ppp_wickn.correlator_dressed), from the blocks eigenbasis/particle/dressed/ that the propagator program writes with
  `measurements: dressedSources: true`.
  --all-time-sources: every time slice as a source, from the blocks eigenbasis/particle/allTimeSources/ that the
  propagator program writes with `measurements: allTimeSources: true` ((Nt, T_max+1, m, m), sinks at most T_max slices
  later or earlier): the correlators at tau <= T_max and tau >= Nt - T_max then average over all Nt sources (blocks
  all_time_blocks). The tau in between come from the sources invM[t,<s>] if all configurations have them, otherwise they are
  nan (measured with Number Time Sources: 0); keep them out of fits. The contractions take Nt (2 T_max + 1) pairs of
  times instead of n_src Nt.

Per configuration and sector (ppp_wickn.correlator, tested against exact Fock-space traces in test_ppp_wickn.py):
  correlator[i, j, tau] = 1/n_src sum_s <O_i(s + tau) O_j^+(s)>, the full (not connected) physical correlator:
      operator-ordered at tau = 0 (contact terms included), antiperiodic sign applied to odd operators whose sink
      wraps around the time boundary
      --disconnected sources (the default): the full Wick contraction per source, disconnected part included.
      --disconnected slices: the fully disconnected part <O_i(s + tau)><O_j^+(s)> averaged over ALL time slices
      instead (ppp_wickn.disconnected_shift, stored as disconnected_shift). Same mean, but NOT for bridge-link
      ensembles: they sample configurations near zeros of the determinant, where G ~ u v^T / lambda. A determinant of
      G entries is linear in 1/lambda (matrix determinant lemma), so the full contraction is at most ~1/lambda^2
      (both spins), which the measure ~lambda^2 cancels; the product of two separate one-point determinants is
      ~1/lambda^4, and the shift, which separates it from the connected terms, has infinite variance for multi-field
      operators (V2 decapentaene, N_t = 192: one configuration at s_min/s_max = 3e-7 gave a bin 1e7 times the
      median). ppp_analysis.WickChain subtracts a stored shift by default.
  expectation[:, i] = (<O_i>, <O_i^+>), averaged over all time slices; subtract <O_i><O_j^+> (ensemble averages)
      in the analysis for operators with the quantum numbers of the vacuum
  with --dressed: correlator_dressed[i, j, tau] = K_ij(tau) and expectation_dressed[j], the first derivatives of
      <O_i(s + tau) O_j^+(s; a)> and <O_j^+(s; a)> in the strength a of the dressing (sink operators plain), averaged
      over the source slices. a is chosen in the analysis: the correlator of the dressed sources is C + a K

Output (plain h5py; b = bin of --bin consecutive configurations; bins of weight * value, as in stage 2):
  attrs                         stage = "wick", VERSION, name, Nt, Nx, beta, delta, mu, sources, m, bin, n_bins,
                                n_configs, contact_terms = 1, wrap_sign = 1, ops_file, input_h5,
                                disconnected ("all slices" or "sources"), weights_from ("stage1", "npz", "measured", "window", "none")
                                with --all-time-sources: sources = all slices, all_time_range = T_max, middle_sources
                                = the sources of the tau in between (empty: nan)
  weights                       (b,) bin averages of the weight (1 without bridge link and phase)
  config/first_id               (b,) first configuration id of every bin
  window/eigenvectors           (Nx, m) the measured window; adapted_basis (m, m) if the set has one
  sectors/<name>/{labels, charge, twoS, twoM}
  sectors/<name>/correlator     (b, Nt, n, n) complex
  sectors/<name>/expectation    (b, 2, n) complex
  sectors/<name>/correlator_dressed   (b, Nt, n, n) complex, expectation_dressed (b, n) complex: with --dressed
  sectors/<name>/disconnected_shift  (b, Nt, n, n) complex, neutral S_z = 0 sectors with --disconnected slices:
                                the all-slice minus the source estimate of the disconnected part, already in
                                `correlator` (correlator - disconnected_shift = the source estimate, VERSION 1)
ppp_analysis.WickChain reads it; ppp_analysis.wick_bins forms the reweighted pseudo-bins.
"""

import argparse
import datetime
import os
import sys
import time

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_analysis as pa  # noqa: E402
import ppp_reduce as r1  # noqa: E402
import ppp_wickn as wn  # noqa: E402

VERSION = 2               # 2: disconnected part over all time slices (2026-12-07)


def blocks(group, sources, Nt):
    """(F, B, E) of one configuration from its eigenbasis group (rows of the stored blocks are absolute times)"""
    tt = np.arange(Nt)
    F = np.array([r1.read_tensor(group[f"invM[t,{s}]"])[(s + tt) % Nt] for s in sources])
    B = np.array([r1.read_tensor(group[f"invM[{s},t]"])[(s + tt) % Nt] for s in sources])
    return F, B, r1.read_tensor(group["invM[t,t]"])


def dressed_blocks(group, sources, Nt):
    """(Fd, Bd, D) of one configuration, the blocks with the dressed source vectors (ppp_wickn.correlator_dressed)"""
    if "dressed" not in group:
        raise SystemExit(f"{group.name} has no dressed source vectors: run the propagator program on the ensemble with "
                         "measurements: dressedSources: true (it adds them and keeps the rest)")
    g, tt = group["dressed"], np.arange(Nt)
    Fd = np.array([r1.read_tensor(g[f"invM[t,{s}]"])[(s + tt) % Nt] for s in sources])
    Bd = np.array([r1.read_tensor(g[f"invM[{s},t]"])[(s + tt) % Nt] for s in sources])
    return Fd, Bd, np.array([r1.read_tensor(g[f"d[{s}]"]) for s in sources])


ALL_TIMES = "allTimeSources"          # propagators from every time slice (eigenbasis measurement)


def all_time_range(chain, ids, dressed=False):
    """T_max of the all-slice propagators (with dressed also of the dressed ones) of the configurations ids: the
    shortest range among them"""
    T = []
    for i in ids:
        g = chain[f"{i}/propagator/eigenbasis/particle"]
        if ALL_TIMES not in g:
            raise SystemExit(f"{g.name} has no {ALL_TIMES}: run the propagator program on the ensemble with "
                             "measurements: allTimeSources: true (it adds them and keeps the rest)")
        for name in ("invM[s+T,s]", "dressed/invM[s+T,s]d[s]") if dressed and "dressed" in g[ALL_TIMES] else ("invM[s+T,s]",):
            T.append(int(g[f"{ALL_TIMES}/{name}"].attrs["shape"][1]) - 1)
    return min(T)


def common_sources(chain, ids, dressed=False):
    """the time sources that every configuration in ids was measured with (with dressed: also with dressed vectors)"""
    common = None
    for i in ids:
        g = chain[f"{i}/propagator/eigenbasis/particle"]
        have = set(r1.sources_of(g))
        if dressed:
            have &= set(r1.sources_of(g["dressed"])) if "dressed" in g else set()
        common = have if common is None else common & have
    return sorted(common)


def all_times(Nt, T):
    """the tau (time slices) with every slice as a source: 0 ... T, and Nt - T ... Nt - 1 (sinks earlier than the source)"""
    return np.r_[np.arange(T + 1), np.arange(max(Nt - T, T + 1), Nt)]


def all_time_blocks(group, Nt, T, dressed=False):
    """(F, B) of ppp_wickn with every time slice s as a source, at the tau of all_times(Nt, T); with dressed (Fd, Bd, D), the
    source vectors dressed. The datasets hold pairs of times (s, s + T), entry (s, T): with the source at the earlier time
    for tau = T, at the later time for tau = Nt - T, i.e. entry (s - T, T) for the source s."""
    g = group[ALL_TIMES]
    if dressed and "dressed" not in g:
        raise SystemExit(f"{g.name} has no dressed source vectors: run the propagator program on the ensemble with "
                         "measurements: allTimeSources: true, dressedSources: true (it adds them and keeps the rest)")
    if dressed:
        early = "dressed/invM[s+T,s]d[s]", "dressed/d[s]invM[s,s+T]"
        late = "dressed/invM[s,s+T]d[s+T]", "dressed/d[s+T]invM[s+T,s]"
    else:
        early = "invM[s+T,s]", "invM[s,s+T]"
        late = early[::-1]
    taus = all_times(Nt, T)
    k = Nt - taus[T + 1:]
    s = (np.arange(Nt)[:, None] - k) % Nt
    read = {name: r1.read_tensor(g[name]) for name in {*early, *late}}
    out = tuple(np.concatenate([read[a][:, :T + 1], read[b][s, k]], axis=1) for a, b in zip(early, late))
    return (*out, r1.read_tensor(g["dressed/d[s]"])) if dressed else out


SITE_DIAG = "diag(invM[t,t])"        # site-basis diagonal of the equal-time propagator (eigenbasis measurement)


def window_bridge_weight(E, V, theta, slc):
    """1/Lambda of one configuration from its equal-time eigenbasis blocks E (Nt, m, m) on a complete window
    (V unitary, m = Nx): G(t, t) = V E(t) V^+ in the site basis, then ppp_reduce.bridge_lambda"""
    Gtt = V @ E @ np.conj(V).T
    lam, _ = r1.bridge_lambda(r1.bridge_block(Gtt, slc), theta)
    return 1.0 / lam


def measured_bridge_weight(group, theta, slc):
    """1/Lambda of one configuration from the site-basis diagonal of its equal-time propagator, diag(invM[t,t])
    (Nt, Nx) in its eigenbasis group (written by the eigenbasis measurement; any window)"""
    lam, _ = r1.bridge_lambda_diagonal(r1.bridge_block(r1.read_tensor(group[SITE_DIAG]), slc), theta)
    return 1.0 / lam


def weight_source(args, yml, fin, name, V, probe=None):
    """how the per-configuration weights are obtained: ("stage1", None), ("npz", None), ("measured", (theta, slice)),
    ("window", (theta, slice)) or ("none", None); raises SystemExit when none works. probe: the eigenbasis group of
    the first configuration (particle species); "measured" if it has diag(invM[t,t])."""
    sysyml = yml["system"]
    complex_action = float(sysyml.get("mu", 0.0)) != 0.0 or float(sysyml.get("offset", 0.0)) != 0.0
    if args.stage1:
        return "stage1", None
    if args.weights:
        return "npz", None
    bridge = f"{name}/Meta/bridge" in fin
    if complex_action:
        raise SystemExit("complex-action run: --stage1 or --weights is needed for the weights")
    if not bridge:
        return "none", None
    complete = V is not None and V.shape[0] == V.shape[1] and np.allclose(np.conj(V).T @ V, np.eye(V.shape[1]),
                                                                          atol=1e-10)
    settings = r1.bridge_settings(yml, fin[f"{name}/Meta/bridge"])
    if probe is not None and SITE_DIAG in probe:
        return "measured", settings
    if not complete:
        raise SystemExit(f"bridge-link run on a partial window measured without {SITE_DIAG}: rerun the propagator "
                         "measurement on the stored fields (it adds only that dataset), or give --stage1 or --weights")
    return "window", settings


def load_weights(wfrom, args, ids):
    """{id: weight} of every configuration in ids for the sources "stage1" and "npz"; None otherwise (weights
    computed per configuration, config_weight) or for a stage-1 file without weights"""
    if wfrom == "stage1":
        st1 = pa.Chain(args.stage1)
        w_all = pa.config_weights(st1)
        if w_all is None:
            return None
        path, file_ids = args.stage1, st1.ids
    elif wfrom == "npz":
        with np.load(args.weights) as wf:
            path, file_ids, w_all = args.weights, wf["ids"], wf["weight"]
    else:
        return None
    pos = {int(i): k for k, i in enumerate(file_ids)}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} configurations are missing in {path} (first {missing[0]})")
    return {i: w_all[pos[i]] for i in ids}


def config_weight(wfrom, bridge_set, w_cfg, cfg_id, group, E, V):
    """the weight of configuration cfg_id: group its eigenbasis group (particle), E its equal-time blocks"""
    if wfrom == "measured":
        if SITE_DIAG not in group:
            raise SystemExit(f"configuration {cfg_id} has no {SITE_DIAG} (measured before it was written?): rerun the "
                             "propagator measurement on the stored fields, or give --stage1 or --weights")
        return measured_bridge_weight(group, *bridge_set)
    if wfrom == "window":
        return window_bridge_weight(E, V, *bridge_set)
    return 1.0 if w_cfg is None else w_cfg[cfg_id]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("yml")
    p.add_argument("--ops", required=True, help="operator set (ppp_wickn.save_operator_set)")
    p.add_argument("--h5", help="ensemble file (default: fileIO: h5file of the yml)")
    wg = p.add_mutually_exclusive_group()
    wg.add_argument("--stage1", help="stage-1 file of the same chain (per-configuration weights)")
    wg.add_argument("--weights", help="npz with arrays ids and weight (per-configuration weights)")
    p.add_argument("-o", "--output", help="output file (default: wick/<h5 name>)")
    p.add_argument("--bin", type=int, default=1)
    p.add_argument("--max-configs", type=int, default=0)
    p.add_argument("--sectors", help="only these sectors (comma-separated names)")
    p.add_argument("--dressed", action="store_true",
                   help="also the correlators with dressed source operators (needs measurements: dressedSources)")
    p.add_argument("--all-time-sources", action="store_true",
                   help="every time slice as a source (needs measurements: allTimeSources)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--disconnected", choices=["slices", "sources"], default="sources",
                   help="estimate of the fully disconnected part <O_i><O_j^+>: the source slices of the connected "
                        "part (default) or all time slices (infinite variance on bridge-link ensembles; see above)")
    args = p.parse_args(argv)
    if args.all_time_sources and args.disconnected == "slices":
        p.error("--disconnected slices has nothing to add to --all-time-sources: every slice is a source")

    with open(args.yml) as fh:
        yml_text = fh.read()
    yml = yaml.safe_load(yml_text)
    sysyml = yml["system"]
    name, Nt, beta = sysyml["name"], int(sysyml["Nt"]), float(sysyml["beta"])
    mu = float(sysyml.get("mu", 0.0))
    h5in = args.h5 or yml["fileIO"]["h5file"]
    out = args.output or os.path.join("wick", os.path.basename(h5in))
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    sectors, m, Vops = wn.load_operator_set(args.ops)
    if args.sectors:
        want = args.sectors.split(",")
        unknown = [s for s in want if s not in sectors]
        if unknown:
            raise SystemExit(f"sectors {unknown} are not in {args.ops}")
        sectors = {s: sectors[s] for s in want}
    U = wn.load_adapted_basis(args.ops)            # operators in adapted orbitals: rotate the blocks (ppp_opset)
    plans = {s: wn.Plan(ops, ops) for s, (_, ops, _) in sectors.items()}
    # sectors whose operators can have one-point functions (neutral, S_z = 0): the disconnected part is shifted there
    neutral = {s for s, (_, _, qn) in sectors.items() if np.all(qn["charge"] == 0) and np.all(qn["twoM"] == 0)}
    shift = args.disconnected == "slices"
    for s, pl in plans.items():
        print(f"sector {s}: {pl.n_i} operators, {pl.n_term_pairs()} term pairs")

    with h5py.File(h5in, "r") as fin:
        chain = fin[f"{name}/markovChain"]
        ids = sorted(int(k) for k in chain.keys() if k.isdigit() and f"{k}/propagator/eigenbasis/particle" in chain)
        if not ids:
            raise SystemExit(f"no configuration with propagator/eigenbasis/particle in {h5in}")
        if args.max_configs:
            ids = ids[:args.max_configs]
        meta = f"{name}/Meta/propagator/eigenbasis/eigenvectors"
        V = r1.read_tensor(fin[meta]) if meta in fin else None
        if V is not None and V.shape[1] != m:
            raise SystemExit(f"the window of {h5in} has {V.shape[1]} orbitals, the operator set {m}")
        if V is not None and Vops is not None and not np.allclose(V if U is None else V @ U, Vops, atol=1e-10):
            raise SystemExit("the operator set was built on another window than the measured one")
        probe = chain[f"{ids[0]}/propagator/eigenbasis/particle"]
        wfrom, bridge_set = weight_source(args, yml, fin, name, V, probe)
        sources = r1.sources_of(probe)
        if not sources and not args.all_time_sources:
            raise SystemExit(f"{h5in} has no propagators invM[t,<s>] (measured with Number Time Sources: 0): use "
                             "--all-time-sources")
        T_all, some, sources_dressed = 0, bool(sources), sources
        if args.all_time_sources:
            # the tau in between: only from sources that all configurations have (an ensemble can have configurations
            # measured before, with sources, next to others with the all-slice propagators only)
            T_all, sources = all_time_range(chain, ids, args.dressed), common_sources(chain, ids)
            sources_dressed = common_sources(chain, ids, dressed=True) if args.dressed else []
            some = some or any(r1.sources_of(chain[f"{i}/propagator/eigenbasis/particle"]) for i in ids)
    w_cfg = load_weights(wfrom, args, ids)
    every, near = np.arange(Nt), all_times(Nt, T_all) if args.all_time_sources else np.arange(Nt)
    middle = np.setdiff1d(every, near)                  # tau without all-slice propagators: from `sources`, or nan
    if args.all_time_sources:
        print(f"every time slice as a source for tau <= {T_all * beta / Nt:g} and tau >= {beta - T_all * beta / Nt:g}"
              + ("" if not len(middle) else f"; in between {len(sources)} sources" if sources else "; nan in between")
              + (" (not every configuration has the same other sources)" if len(middle) and some and not sources else "")
              + ("; dressed: nan in between" if len(middle) and args.dressed and sources and sources_dressed != sources else ""))

    B = max(1, args.bin)
    nb = len(ids) // B
    ids = ids[:nb * B]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    t_start = last = time.time()
    with h5py.File(h5in, "r") as fin, h5py.File(tmp, "w") as fo:
        a = fo.attrs
        a.update(dict(stage="wick", VERSION=VERSION, name=name, Nt=Nt, Nx=int(sysyml["nions"]), beta=beta,
                      delta=beta / Nt, mu=mu, sources=every if args.all_time_sources else np.array(sources), m=m, bin=B, n_bins=nb, n_configs=nb * B,
                      contact_terms=1, wrap_sign=1, ops_file=os.path.abspath(args.ops), input_h5=os.path.abspath(h5in),
                      disconnected="all slices" if shift else "sources", weights_from=wfrom,
                      input_yml_text=yml_text, created=datetime.datetime.now().isoformat(timespec="seconds")))
        if args.all_time_sources:
            a.update(all_time_range=T_all, middle_sources=np.array(sources if len(middle) else [], int))
        dtype_w = complex if (w_cfg is not None and np.iscomplexobj(next(iter(w_cfg.values())))) else float
        dw = fo.create_dataset("weights", (nb,), dtype_w)
        dfirst = fo.create_dataset("config/first_id", (nb,), np.int64)
        if V is not None:
            fo["window/eigenvectors"] = V
        if U is not None:
            fo["adapted_basis"] = U
        dsets = {}
        for s, (labels, ops, qn) in sectors.items():
            g = fo.create_group(f"sectors/{s}")
            g["labels"] = np.array(labels, dtype=h5py.string_dtype())
            for k, v in qn.items():
                g[k] = v
            n = len(ops)
            dsets[s] = (g.create_dataset("correlator", (nb, Nt, n, n), complex),
                        g.create_dataset("expectation", (nb, 2, n), complex),
                        g.create_dataset("disconnected_shift", (nb, Nt, n, n), complex)
                        if (shift and s in neutral) else None,
                        (g.create_dataset("correlator_dressed", (nb, Nt, n, n), complex),
                         g.create_dataset("expectation_dressed", (nb, n), complex)) if args.dressed else None)
        chain = fin[f"{name}/markovChain"]
        for b in range(nb):
            acc = {s: [0.0, 0.0, 0.0, 0.0, 0.0] for s in sectors}
            wsum = 0.0
            for i in ids[b * B:(b + 1) * B]:
                g = chain[f"{i}/propagator/eigenbasis/particle"]
                E = r1.read_tensor(g["invM[t,t]"])
                w = config_weight(wfrom, bridge_set, w_cfg, i, g, E, V)
                # (sources, tau, F, B, dressed blocks): one set, or two with --all-time-sources (near and middle tau)
                sets = []
                if args.all_time_sources:
                    sets.append((every, near, *all_time_blocks(g, Nt, T_all),
                                 all_time_blocks(g, Nt, T_all, dressed=True) if args.dressed else None))
                if sources and (len(middle) or not args.all_time_sources):
                    tau = np.r_[0, middle] if args.all_time_sources else every      # tau = 0: the dressed E(s) need it
                    F, Bk = (x[:, tau] for x in blocks(g, sources, Nt)[:2])
                    with_d = args.dressed and (sources_dressed == sources or not args.all_time_sources)
                    Fd, Bd, D = dressed_blocks(g, sources, Nt) if with_d else (None, None, None)
                    sets.append((np.array(sources), tau, F, Bk, (Fd[:, tau], Bd[:, tau], D) if with_d else None))
                if U is not None:
                    E = wn.rotate_blocks(U, E)[0]
                    sets = [(src, tau, *wn.rotate_blocks(U, F, Bk), wn.rotate_blocks(U, *Xd) if Xd is not None else None)
                            for src, tau, F, Bk, Xd in sets]
                wsum = wsum + w
                for s, (_, ops, _) in sectors.items():
                    n = len(ops)
                    C = np.full((n, n, Nt), np.nan, complex)
                    K = C.copy()
                    for src, tau, F, Bk, Xd in reversed(sets):              # tau = 0 from the first set
                        C[..., tau] = wn.correlator(plans[s], F, Bk, E, src, taus=tau)
                        if Xd is not None:
                            K[..., tau] = wn.correlator_dressed(plans[s], F, Bk, E, *Xd, src, beta / Nt, taus=tau)
                    one = wn.one_point(ops, E)                               # (2, n, Nt)
                    if shift and s in neutral:
                        dD = wn.disconnected_shift(one[0], one[1], sources)
                        C = C + dD
                        acc[s][2] = acc[s][2] + w * np.moveaxis(dD, 2, 0)
                    acc[s][0] = acc[s][0] + w * np.moveaxis(C, 2, 0)
                    acc[s][1] = acc[s][1] + w * one.mean(axis=-1)
                    if args.dressed:
                        acc[s][3] = acc[s][3] + w * np.moveaxis(K, 2, 0)
                        src, _, _, _, Xd = sets[0]
                        acc[s][4] = acc[s][4] + w * wn.one_point_dressed(ops, E, *Xd[:2], src, beta / Nt).mean(axis=1)
            dw[b] = wsum / B
            dfirst[b] = ids[b * B]
            for s in sectors:
                dsets[s][0][b] = acc[s][0] / B
                dsets[s][1][b] = acc[s][1] / B
                if dsets[s][2] is not None:
                    dsets[s][2][b] = acc[s][2] / B
                if dsets[s][3] is not None:
                    dsets[s][3][0][b] = acc[s][3] / B
                    dsets[s][3][1][b] = acc[s][4] / B
            if time.time() - last > 60 or b == nb - 1:
                last = time.time()
                print(f"  bin {b + 1}/{nb} ({(b + 1) * B} configurations, {time.time() - t_start:.0f} s)", flush=True)
    os.replace(tmp, out)
    print(f"wrote {out}: {nb} bins of {B}, {len(sectors)} sectors, window of {m} orbitals, "
          + ("every time slice as a source" if args.all_time_sources else f"sources {sources}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

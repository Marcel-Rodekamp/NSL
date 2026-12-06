#!/usr/bin/env python3
"""Reduction with the general Wick engine: correlator matrices of multi-fermion operators of a measured ensemble.

    python ppp_reduce_wick.py chain.yml --ops opset.h5 [--h5 chain.h5] [--stage1 reduced.h5 | --weights w.npz]
                              [-o wick.h5] [--bin 1] [--max-configs N] [--overwrite]

Input
  chain.yml, and its h5 file (fileIO: h5file) with window-projected propagators of every configuration, written by
  Executables/Hubbard/propagator with `measurements: type: eigenbasis` (possibly run on the stored fields):
      <name>/markovChain/<id>/propagator/eigenbasis/particle/invM[t,<s>], invM[<s>,t], invM[t,t]   (Nt, m, m)
  and the window in <name>/Meta/propagator/eigenbasis/eigenvectors. Only the particle species is read: in the
  charge basis the spin-down propagator equals it (ppp_wickn).
  --ops: an operator set (ppp_wickn.save_operator_set): sectors of operators on the same window.
  --stage1: the stage-1 file of the same chain (ppp_reduce.py or measure_PPP); required for bridge-link or complex-
  action runs. Its per-configuration weights (ppp_analysis.config_weights: 1/Lambda, e^{-i Im S}) multiply every
  value before binning, exactly as in stages 1 and 2.
  --weights: instead of --stage1, an npz file with the arrays `ids` and `weight` (real or complex) per configuration,
  e.g. 1/Lambda recomputed from the stored fields when the measurement has no stage-1 file (window-only measurements
  of large lattices). Every reduced configuration must be listed.

Per configuration and sector (ppp_wickn.correlator, tested against exact Fock-space traces in test_ppp_wickn.py):
  correlator[i, j, tau] = 1/n_src sum_s <O_i(s + tau) O_j^+(s)>, the full (not connected) physical correlator:
      operator-ordered at tau = 0 (contact terms included), antiperiodic sign applied to odd operators whose sink
      wraps around the time boundary
  expectation[:, i] = (<O_i>, <O_i^+>), averaged over all time slices; subtract <O_i><O_j^+> (ensemble averages)
      in the analysis for operators with the quantum numbers of the vacuum

Output (plain h5py; b = bin of --bin consecutive configurations; bins of weight * value, as in stage 2):
  attrs                         stage = "wick", VERSION, name, Nt, Nx, beta, delta, mu, sources, m, bin, n_bins,
                                n_configs, contact_terms = 1, wrap_sign = 1, ops_file, input_h5
  weights                       (b,) bin averages of the weight (1 without bridge link and phase)
  config/first_id               (b,) first configuration id of every bin
  window/eigenvectors           (Nx, m)
  sectors/<name>/{labels, charge, twoS, twoM}
  sectors/<name>/correlator     (b, Nt, n, n) complex
  sectors/<name>/expectation    (b, 2, n) complex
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

VERSION = 1


def blocks(group, sources, Nt):
    """(F, B, E) of one configuration from its eigenbasis group (rows of the stored blocks are absolute times)"""
    tt = np.arange(Nt)
    F = np.array([r1.read_tensor(group[f"invM[t,{s}]"])[(s + tt) % Nt] for s in sources])
    B = np.array([r1.read_tensor(group[f"invM[{s},t]"])[(s + tt) % Nt] for s in sources])
    return F, B, r1.read_tensor(group["invM[t,t]"])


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
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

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
    plans = {s: wn.Plan(ops, ops) for s, (_, ops, _) in sectors.items()}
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
        if V is not None and Vops is not None and not np.allclose(V, Vops, atol=1e-10):
            raise SystemExit("the operator set was built on another window than the measured one")
        bridge = f"{name}/Meta/bridge" in fin
        sources = r1.sources_of(chain[f"{ids[0]}/propagator/eigenbasis/particle"])

    w_cfg = None
    if args.stage1:
        st1 = pa.Chain(args.stage1)
        w_all = pa.config_weights(st1)
        if w_all is not None:
            pos = {int(i): k for k, i in enumerate(st1.ids)}
            missing = [i for i in ids if i not in pos]
            if missing:
                raise SystemExit(f"{len(missing)} configurations are missing in {args.stage1} (first {missing[0]})")
            w_cfg = {i: w_all[pos[i]] for i in ids}
    elif args.weights:
        wf = np.load(args.weights)
        pos = {int(i): k for k, i in enumerate(wf["ids"])}
        missing = [i for i in ids if i not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} configurations are missing in {args.weights} (first {missing[0]})")
        w_cfg = {i: wf["weight"][pos[i]] for i in ids}
    elif bridge or mu != 0.0 or float(sysyml.get("offset", 0.0)) != 0.0:
        raise SystemExit("bridge-link or complex-action run: --stage1 or --weights is needed for the weights")

    B = max(1, args.bin)
    nb = len(ids) // B
    ids = ids[:nb * B]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    t_start = last = time.time()
    with h5py.File(h5in, "r") as fin, h5py.File(tmp, "w") as fo:
        a = fo.attrs
        a.update(dict(stage="wick", VERSION=VERSION, name=name, Nt=Nt, Nx=int(sysyml["nions"]), beta=beta,
                      delta=beta / Nt, mu=mu, sources=np.array(sources), m=m, bin=B, n_bins=nb, n_configs=nb * B,
                      contact_terms=1, wrap_sign=1, ops_file=os.path.abspath(args.ops), input_h5=os.path.abspath(h5in),
                      input_yml_text=yml_text, created=datetime.datetime.now().isoformat(timespec="seconds")))
        dtype_w = complex if (w_cfg is not None and np.iscomplexobj(next(iter(w_cfg.values())))) else float
        dw = fo.create_dataset("weights", (nb,), dtype_w)
        dfirst = fo.create_dataset("config/first_id", (nb,), np.int64)
        if V is not None:
            fo["window/eigenvectors"] = V
        dsets = {}
        for s, (labels, ops, qn) in sectors.items():
            g = fo.create_group(f"sectors/{s}")
            g["labels"] = np.array(labels, dtype=h5py.string_dtype())
            for k, v in qn.items():
                g[k] = v
            n = len(ops)
            dsets[s] = (g.create_dataset("correlator", (nb, Nt, n, n), complex),
                        g.create_dataset("expectation", (nb, 2, n), complex))
        chain = fin[f"{name}/markovChain"]
        for b in range(nb):
            acc = {s: [0.0, 0.0] for s in sectors}
            wsum = 0.0
            for i in ids[b * B:(b + 1) * B]:
                F, Bk, E = blocks(chain[f"{i}/propagator/eigenbasis/particle"], sources, Nt)
                w = 1.0 if w_cfg is None else w_cfg[i]
                wsum = wsum + w
                for s, (_, ops, _) in sectors.items():
                    C = wn.correlator(plans[s], F, Bk, E, sources)          # (n, n, Nt)
                    acc[s][0] = acc[s][0] + w * np.moveaxis(C, 2, 0)
                    acc[s][1] = acc[s][1] + w * wn.expectation(ops, E)
            dw[b] = wsum / B
            dfirst[b] = ids[b * B]
            for s in sectors:
                dsets[s][0][b] = acc[s][0] / B
                dsets[s][1][b] = acc[s][1] / B
            if time.time() - last > 60 or b == nb - 1:
                last = time.time()
                print(f"  bin {b + 1}/{nb} ({(b + 1) * B} configurations, {time.time() - t_start:.0f} s)", flush=True)
    os.replace(tmp, out)
    print(f"wrote {out}: {nb} bins of {B}, {len(sectors)} sectors, window of {m} orbitals, sources {sources}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""GEVP spectrum of the multi-fermion correlators of one run (ppp_reduce_wick.py files), with a heavy-tail check.

    python ppp_wick_spectrum.py run.yml --ops ops.h5 --wick wick/run_c*.h5 [--binsize B] [--discard D]
                                [--t0 0.5] [--td 1.0] [--window 0.5 3.0] [--max-rel-err 0.25]
                                [--tails warn|clip|off] [--sectors ...] [--nops N] [--select SECTOR=SPEC ...]
                                [-o report.txt]

For lattices without an exact reference (ppp_edcheck.py does the same with one). Per sector of the operator set
(ppp_opset.py), with the vacuum channel's <O_i><O_j^+> subtracted (ppp_analysis.wick_bins):
  - GEVP energies: ppp_analysis.state_energies (vectors from the mean at t0, td; one-exponential fits of the
    projected correlators in `window`, cut where the signal is lost), E/kappa with jackknife errors;
  - tails: ppp_analysis.wick_tail_profile, the Hill exponent alpha of the diagonal correlators per configuration
    (per Wick bin if the files were reduced with --bin > 1) on a grid of tau, and tau_tail, up to which the median
    alpha >= 2. Beyond tau_tail the variance is infinite and bin errors are unreliable: in V0 of the singlet-fission
    validation the four-field correlators reached z^2 = 2.5-3 against exact there. --tails warn (default) marks
    states whose fit window reaches beyond tau_tail ("beyond tails"), clip ends the windows at tau_tail, off skips
    the check.
Operator subsets (chosen in the analysis from files reduced with a larger set): --nops N keeps the first N operators
of every sector (ppp_opset orders them by their non-interacting energy, so this is the set of --nmax N exactly);
--select SECTOR=0-3,5 keeps those operators of one sector (indices as in the operator set's labels; overrides --nops).
Sectors of the operator set that the Wick files do not hold (ppp_reduce_wick.py --sectors) are skipped.
Null sectors (ppp_opset --null-test) mix C-odd and C-even operators and are skipped (ppp_edcheck tests them).
Times (t0, td, window) are imaginary times tau in units of 1/kappa; energies are E/kappa. The report is also
written as <output>.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppp_analysis as pa  # noqa: E402
from ppp_edcheck import sector_info  # noqa: E402


def sector_spectrum(name, chains, info, binsize, delta, t0, td, window, max_rel_err, tails="warn", samples=False):
    vac = bool(info["vacuum"])
    bins = pa.wick_bins(chains, name, binsize, subtract_vacuum=vac)
    prof = pa.wick_tail_profile(chains, name) if tails != "off" else None
    st = pa.state_energies(bins, delta, t0, td, window, max_rel_err=max_rel_err)
    if prof is not None and tails == "clip" and np.isfinite(prof["tau_tail"]):
        clipped = [pa.clip_window(w, prof["t_tail"]) for w in st["windows"]]
        st = pa.state_energies(bins, delta, t0, td, window, max_rel_err=max_rel_err,
                               overrides={k: w or (0, 0) for k, w in enumerate(clipped)})
        st["windows"] = clipped
        for k, w in enumerate(clipped):
            if w is None:
                st["E"][k] = st["dE"][k] = np.nan
    res = dict(sector=name, n=bins.shape[-1], nbins=len(bins), vacuum=vac, labels=chains[0].sectors[name]["labels"],
               operators=(chains[0].operators[name].tolist() if name in chains[0].operators else None),
               E=st["E"].tolist(), dE=st["dE"].tolist(),
               windows=[[w[0] * delta, w[1] * delta] if w else None for w in st["windows"]],
               Eeff=st["Eeff"].tolist(), Eeff_err=st["Eeff_err"].tolist())
    if samples:
        res["E_jk"] = st["E_jk"].tolist()
    if prof is not None:
        res["tails"] = dict(taus=prof["taus"].tolist(), alpha=prof["alpha"].tolist(),
                            alpha_min_op=np.asarray(prof["alpha_min_op"]).tolist(), tau_tail=prof["tau_tail"],
                            per=prof["per"], note=pa.tail_note(prof))
        res["beyond_tails"] = [bool(w is not None and np.isfinite(prof["tau_tail"]) and w[1] > prof["t_tail"])
                               for w in st["windows"]]
    return res


def report(results):
    lines = []
    for r in results:
        lines.append(f"{r['sector']:26s} n={r['n']:2d} bins={r['nbins']:4d}" + ("  [vacuum subtracted]" if r["vacuum"] else ""))
        if "tails" in r:
            lines.append("    " + r["tails"]["note"])
        for k, (E, dE, w) in enumerate(zip(r["E"], r["dE"], r["windows"])):
            if w is None or not np.isfinite(E):
                continue
            beyond = "  beyond tails" if r.get("beyond_tails", [False] * (k + 1))[k] else ""
            lines.append(f"    state {k}: E = {E:.4f}({dE:.4f})  (tau {w[0]:g}-{w[1]:g}){beyond}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("yml")
    p.add_argument("--ops", required=True)
    p.add_argument("--wick", nargs="+", required=True, help="ppp_reduce_wick.py files of the chains")
    p.add_argument("--binsize", type=int, default=0, help="configurations per bin (default: n_configs / 200)")
    p.add_argument("--discard", type=int, default=0, help="configurations to drop at the start of every chain")
    p.add_argument("--t0", type=float, default=0.5)
    p.add_argument("--td", type=float, default=1.0)
    p.add_argument("--window", type=float, nargs=2, default=(0.5, 3.0))
    p.add_argument("--max-rel-err", type=float, default=0.25)
    p.add_argument("--tails", choices=["warn", "clip", "off"], default="warn",
                   help="heavy-tail check: mark (warn) or end (clip) fit windows beyond tau_tail, or skip it (off)")
    p.add_argument("--sectors", nargs="+", default=None)
    p.add_argument("--nops", type=int, default=None, help="the first N operators of every sector")
    p.add_argument("--select", nargs="+", default=[], metavar="SECTOR=SPEC",
                   help="operators of one sector, SPEC comma-separated indices or ranges a-b (overrides --nops)")
    p.add_argument("--samples", action="store_true",
                   help="also write the jackknife samples E_jk (state, bin) per sector to the json; the bins are the same "
                        "in every sector, so differences of energies (e.g. E(S1) - 2E(T1)) get correlated errors")
    p.add_argument("-o", "--output", help="report file (also <output>.json)")
    args = p.parse_args(argv)

    with open(args.yml) as fh:
        yml = yaml.safe_load(fh)
    info = sector_info(args.ops)
    names = [s for s in sorted(info) if (args.sectors is None or s in args.sectors) and info[s]["blocks"] is None]
    sel = pa.operator_subset({s: len(info[s]["labels"]) for s in info if info[s]["blocks"] is None}, args.nops, args.select)
    chains = [pa.WickChain(w, discard=args.discard, operators=sel) for w in args.wick]
    missing = [x for x in names if x not in chains[0].sectors]
    if args.sectors is not None and missing:
        raise SystemExit(f"sectors not in {args.wick[0]}: {' '.join(missing)}")
    names = [x for x in names if x in chains[0].sectors]     # files reduced with --sectors hold only some sectors
    for s in names:
        if s in chains[0].sectors and len(chains[0].sectors[s]["labels"]) != len(sel.get(s, info[s]["labels"])):
            raise SystemExit(f"{s}: {args.wick[0]} and {args.ops} hold different operators")
    delta = chains[0].delta
    nconf = sum(c.nbins * c.bin for c in chains)
    binsize = args.binsize or pa.default_binsize(chains)
    t0, td = pa.tau_slice(args.t0, delta, "t0"), pa.tau_slice(args.td, delta, "td")
    window = pa.tau_window(args.window, delta)
    results = [sector_spectrum(s, chains, info[s], binsize, delta, t0, td, window, args.max_rel_err, args.tails,
                               args.samples)
               for s in names]
    head = (f"# {yml['system']['name']}: beta = {yml['system']['beta']}, Nt = {yml['system']['Nt']}, delta = {delta:g};"
            f" {len(chains)} chains, {nconf} configurations, bins of {binsize}; GEVP t0 = {args.t0:g}, td = {args.td:g},"
            f" window {args.window[0]:g}-{args.window[1]:g} (tau in 1/kappa; energies E/kappa); tails {args.tails}"
            + (f"; operators: first {args.nops} per sector" if args.nops else "")
            + (f"; selected: {' '.join(args.select)}" if args.select else ""))
    text = head + "\n" + report(results)
    print(text)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text + "\n")
        with open(os.path.splitext(args.output)[0] + ".json", "w") as fh:
            json.dump(dict(yml=args.yml, ops=args.ops, beta=yml["system"]["beta"], Nt=yml["system"]["Nt"], delta=delta,
                           chains=len(chains), n_configs=nconf, binsize=binsize, t0=args.t0, td=args.td,
                           window=list(args.window), tails=args.tails, nops=args.nops, select=args.select,
                           results=results), fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

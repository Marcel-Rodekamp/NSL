#!/usr/bin/env python3
"""Three-point functions with a one-body insertion, for transition matrix elements <a|X|b> between the states of two
channels (e.g. the dark 2^1Ag and the bright 1^1Bu of a polyene).

    python ppp_reduce_three.py chain.yml --ops opset.h5 --sink SECTOR --source SECTOR --T 1 1.5 2 2.5 3
                               [--dipole] [--sites LIST|all] [--site-orbits] [--site-operator NAME=A.npy ...]
                               [--h5 chain.h5] [--stage1 reduced.h5] [-o three.h5] [--bin 1] [--max-configs N]
                               [--overwrite]

Input as for ppp_reduce_wick.py: eigenbasis propagators of every configuration (Executables/Hubbard/propagator),
weights from --stage1 or, for a bridge-link run on a complete window, from the equal-time blocks.
--sink, --source: sectors of the operator set (bosonic operators); the source creates the state b at time s, the sink
  annihilates a at s + T.
--T: source-sink separations in 1/kappa. The propagator from the sink to the insertion comes from the blocks of the
  source slice s + T, so every T must be a multiple of the source spacing (Number Time Sources dividing Nt).
Insertions, given in the site basis and written on the measured orbitals (window V, rotated so that the orbitals of
the operator set come first: adapted_basis U, or ppp_wickn.embed_window for a set on part of the window):
  --dipole: the components of sum_i r_i (n_i - 1) whose positions spread (positions centred), named dipole_x, _y,
      _z, in the units of the yml positions (attrs length_unit_angstrom when the ensemble records it)
  --sites LIST|all: the site densities n_i - 1 (comma-separated site indices, from 0), named site_<i>
  --site-orbits: per orbit of the point group of the operator set, n_i - 1 of its first site i projected onto the
      parities that connect the sink and source sectors, X = 1/|G| sum_g chi(g) (n_g(i) - 1) with chi(g) =
      p_sink(g) p_source(g), named orbit_<i>. Between sink and source states <a|X|b> = <a|n_i - 1|b>; the parts of
      n_i - 1 that vanish by symmetry are left out, and so are orbits on which the projection vanishes. The
      generators are those of ppp_opset.symmetry_generators for the yml lattice and must be the ones the set records
      (attrs generators, sector attrs parities); every other site of the orbit follows by symmetry,
      <a|n_g(i) - 1|b> = chi(g) <a|n_i - 1|b>. n_i - 1 is C-odd: with C a symmetry the matrix elements vanish unless
      the sink and source sectors have opposite C (warned).
  --site-operator NAME=A.npy: X = sum_sigma sum_xy A[x, y] c^+_{x sigma} c_{y sigma} for an (Nx, Nx) matrix A
  All need a complete measured window (propagators on all Nx orbitals, eigenvalueIndices: all). On a partial window
  the projection drops the terms that move an electron across its edge, so the result would belong to another
  operator. The operator set may cover part of it (ppp_opset.py --window N): the sink and source operators then
  live on its orbitals while X and the propagators run over all Nx. --project-insertion projects X onto the
  operator window instead (for comparison only: that is the truncated operator).

Per configuration (ppp_wickn.correlator3, checked against exact Fock-space traces in test_ppp_wickn.py f):
  correlator[i, x, j, iT, tau] = 1/n_src sum_s <O_i(s + T) X_x(s + tau) O_j^+(s)>, 0 < tau < T (zero elsewhere), the
      full three-point function (disconnected parts included)
  insertion_source[x, j, iT, tau] = 1/n_src sum_s <X_x(s + tau) O_j^+(s)>: for a sink with the quantum numbers of the
      vacuum, the vacuum term of the correlator is <O_i> times this (subtract the product of ensemble means)
  sink_expectation[i] = <O_i>, source_expectation[j] = <O_j^+>, insertion_expectation[x] = <X_x>, all time slices

Output (h5py; bins of --bin consecutive configurations, every value times the weight, as in the Wick files):
  attrs: stage = "three", VERSION, name, Nt, Nx, beta, delta, mu, sources, m, bin, n_bins, n_configs, sink, source,
         T (slices), T_kappa, ops_file, input_h5, weights_from, input_yml_text, measured_m, insertion, created
         (length_unit_angstrom)
  weights (b,), config/first_id (b,)
  insertions/names, insertions/site (n_x, Nx, Nx), insertions/window (n_x, Nx, Nx; measured orbitals, the set's m
         first), insertions/const (n_x,)
  sink/labels, source/labels
  correlator (b, n_i, n_x, n_j, nT, Tmax + 1), insertion_source (b, n_x, n_j, nT, Tmax + 1)
  sink_expectation (b, n_i), source_expectation (b, n_j), insertion_expectation (b, n_x)
The two-point functions of the same configurations come from ppp_reduce_wick.py --sectors SINK,SOURCE (same --bin).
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
import ppp_reduce_wick as rw  # noqa: E402
import ppp_wickn as wn  # noqa: E402

VERSION = 1


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def sector_attrs(ops, sector):
    """(parities string, C) of a sector of an operator set from ppp_opset.py (C = 0: none)"""
    with h5py.File(ops, "r") as f:
        a = f[f"sectors/{sector}"].attrs
        if "parities" not in a:
            raise SystemExit(f"{ops}: sector {sector} records no parities (an operator set from ppp_opset.py is needed)")
        return _text(a["parities"]), int(a.get("C", 0))


def parity_group(pos, K, V, ops, sink, source):
    """the abelian point group of the operator set as [(perm, chi)]: the site permutation g (site x -> perm[x]) and
    chi(g) = p_sink(g) p_source(g), under which a one-body X can connect a sink state to a source state. The
    generators (ppp_opset.symmetry_generators of the lattice) must be those the set records."""
    import ppp_opset as po
    with h5py.File(ops, "r") as f:
        names = [_text(x) for x in np.atleast_1d(f.attrs.get("generators", ["none"]))]
    names = [] if names == ["none"] else names
    gens = po.symmetry_generators(pos, K, V)
    if [g for g, _ in gens] != names:
        raise SystemExit(f"the lattice's generators {[g for g, _ in gens]} are not those of {ops} {names}")
    ps, pb = sector_attrs(ops, sink)[0], sector_attrs(ops, source)[0]
    if len(ps) != len(names) or len(pb) != len(names):
        raise SystemExit(f"{ops}: {len(names)} generators but parities {ps!r} (sink), {pb!r} (source)")
    group = [(np.arange(len(K)), 1)]
    for (_, perm), a, b in zip(gens, ps, pb):
        chi = 1 if a == b else -1
        group = group + [(np.asarray(perm)[g], c * chi) for g, c in group]
    return group


def orbit_insertions(group, Nx, tol=1e-12):
    """([(orbit_<i>, A, const)], [first sites of the orbits left out]): per orbit, n_i - 1 of its first site i
    projected onto chi, X = 1/|G| sum_g chi(g) (n_g(i) - 1), left out when the projection vanishes"""
    out, empty, seen = [], [], set()
    for i in range(Nx):
        if i in seen:
            continue
        d = np.zeros(Nx)
        for perm, chi in group:
            d[perm[i]] += chi / len(group)
            seen.add(int(perm[i]))
        if np.max(np.abs(d)) < tol:
            empty.append(i)
        else:
            out.append((f"orbit_{i}", np.diag(d), -float(d.sum())))
    return out, empty


def parse_sites(spec, Nx):
    if not spec:
        return []
    sites = list(range(Nx)) if spec == "all" else [int(x) for x in spec.split(",") if x.strip()]
    bad = [i for i in sites if not 0 <= i < Nx]
    if bad:
        raise SystemExit(f"--sites: {bad} not in 0 .. {Nx - 1}")
    return sites


def site_insertions(pos, dipole, extra, Nx, sites=(), group=None):
    """[(name, A (Nx, Nx), const)]: dipole components sum_i r_i (n_i - 1), site densities n_i - 1 (sites), their
    projections per orbit of a parity_group (group), and site operators sum A_xy c^+_x c_y (extra, from .npy files)"""
    out = []
    if dipole:
        r = pos - pos.mean(axis=0)
        for k, axis in enumerate("xyz"[:r.shape[1]]):
            if np.ptp(r[:, k]) > 1e-9:
                out.append((f"dipole_{axis}", np.diag(r[:, k]), -float(np.sum(r[:, k]))))
    for i in sites:
        A = np.zeros((Nx, Nx))
        A[i, i] = 1.0
        out.append((f"site_{i}", A, -1.0))
    if group is not None:
        out += orbit_insertions(group, Nx)[0]
    for spec in extra:
        name, path = spec.split("=", 1)
        A = np.load(path)
        if A.shape != (Nx, Nx):
            raise SystemExit(f"{path}: shape {A.shape}, expected ({Nx}, {Nx})")
        out.append((name, A, 0.0))
    if not out:
        raise SystemExit("no insertion: give --dipole, --sites, --site-orbits and/or --site-operator")
    return out


def add_insertion_args(p):
    p.add_argument("--dipole", action="store_true")
    p.add_argument("--sites", metavar="LIST|all", help="site densities n_i - 1 (comma-separated indices from 0, or all)")
    p.add_argument("--site-orbits", action="store_true",
                   help="per site orbit, n_i - 1 projected onto the parities connecting sink and source")
    p.add_argument("--site-operator", action="append", default=[], metavar="NAME=A.npy")


def insertions_from_args(args, yml, Nx):
    """site_insertions for the options of add_insertion_args (args.ops, args.sink, args.source for the orbits)"""
    pos = np.array(yml["system"]["positions"], float)
    sites = parse_sites(args.sites, Nx)
    group = None
    if args.site_orbits:
        import ppp_opset as po
        K, V, _ = po.lattice_of(yml)
        group = parity_group(pos, K, V, args.ops, args.sink, args.source)
        orb, empty = orbit_insertions(group, Nx)
        print(f"site orbits ({len(group)} group elements): {', '.join(n for n, _, _ in orb)}"
              + (f"; left out (projection vanishes): first sites {empty}" if empty else ""))
    if sites or group is not None:
        cs, cb = sector_attrs(args.ops, args.sink)[1], sector_attrs(args.ops, args.source)[1]
        if cs * cb == 1:
            print(f"warning: sink and source have the same C ({cs:+d}); n_i - 1 is C-odd, so the site matrix elements "
                  "vanish where C is a symmetry", file=sys.stderr)
    return site_insertions(pos, args.dipole, args.site_operator, Nx, sites, group)


def insertion_expectation(xs, consts, E):
    """<X_x> averaged over all time slices from E[t] = <c c^+> on the window: 2 sum_ab x_ab (delta_ab - E[b, a]) + c"""
    return np.array([2 * (np.trace(X) - np.einsum("ab,tba->t", X, E).mean()) + c for X, c in zip(xs, consts)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("yml")
    p.add_argument("--ops", required=True)
    p.add_argument("--sink", required=True, help="sector of the sink operators (the state a of <a|X|b>)")
    p.add_argument("--source", required=True, help="sector of the source operators (the state b)")
    p.add_argument("--T", type=float, nargs="+", required=True, help="source-sink separations in 1/kappa")
    add_insertion_args(p)
    p.add_argument("--h5")
    p.add_argument("--stage1")
    p.add_argument("-o", "--output")
    p.add_argument("--bin", type=int, default=1)
    p.add_argument("--max-configs", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--project-insertion", action="store_true",
                   help="project X onto the orbitals of the operator set (comparison only; see above)")
    args = p.parse_args(argv)

    with open(args.yml) as fh:
        yml_text = fh.read()
    yml = yaml.safe_load(yml_text)
    sysyml = yml["system"]
    name, Nt, beta, Nx = sysyml["name"], int(sysyml["Nt"]), float(sysyml["beta"]), int(sysyml["nions"])
    delta = beta / Nt
    h5in = args.h5 or yml["fileIO"]["h5file"]
    out = args.output or os.path.join("three", os.path.basename(h5in))
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    Ts = []
    for T in args.T:
        n = int(round(T / delta))
        if abs(n * delta - T) > 1e-9 or n < 2:
            raise SystemExit(f"T = {T} is not a whole number (>= 2) of slices of delta = {delta}")
        Ts.append(n)

    sectors, m, Vops = wn.load_operator_set(args.ops)
    for s in (args.sink, args.source):
        if s not in sectors:
            raise SystemExit(f"sector {s} is not in {args.ops}")
    U = wn.load_adapted_basis(args.ops)
    sink_labels, sink_ops, _ = sectors[args.sink]
    src_labels, src_ops, _ = sectors[args.source]
    plan = wn.Plan(sink_ops, src_ops)
    plan_vac = wn.Plan([wn.Operator([(1.0, ())])], src_ops)
    print(f"sink {args.sink}: {len(sink_ops)} operators; source {args.source}: {len(src_ops)}; "
          f"{plan.n_term_pairs()} term pairs")

    with h5py.File(h5in, "r") as fin:
        chain = fin[f"{name}/markovChain"]
        ids = sorted(int(k) for k in chain.keys() if k.isdigit() and f"{k}/propagator/eigenbasis/particle" in chain)
        if not ids:
            raise SystemExit(f"no configuration with propagator/eigenbasis/particle in {h5in}")
        if args.max_configs:
            ids = ids[:args.max_configs]
        V = r1.read_tensor(fin[f"{name}/Meta/propagator/eigenbasis/eigenvectors"])
        if V.shape != (Nx, Nx):
            raise SystemExit(f"the measured window of {h5in} has {V.shape[1]} of {Nx} orbitals: a one-body insertion "
                             "needs all of them (measure the propagators with eigenvalueIndices: all)")
        R = rw.operator_rotation(V, U, Vops, m)
        W = V if R is None else V @ R                      # measured orbitals, the set's m first
        wfrom, bridge_set = rw.weight_source(args, yml, fin, name, V)
        sources = r1.sources_of(chain[f"{ids[0]}/propagator/eigenbasis/particle"])
        lu = f"{name}/Meta/PPP/lengthUnit"
        length_unit = float(fin[lu][()]) if lu in fin else None
    wn.sink_sources(sources, Nt, Ts)                       # every sink time must be a source slice

    ins = insertions_from_args(args, yml, Nx)
    xs = [np.conj(W).T @ A @ W for _, A, _ in ins]
    if args.project_insertion:
        xs = [np.pad(X[:m, :m], ((0, Nx - m), (0, Nx - m))) for X in xs]
    consts = [c for _, _, c in ins]
    print("insertions: " + ", ".join(n for n, _, _ in ins) + f"; T = {Ts} slices; sources {sources}")

    w_cfg = None
    if wfrom == "stage1":
        st1 = pa.Chain(args.stage1)
        w_all = pa.config_weights(st1)
        if w_all is not None:
            where = {int(i): k for k, i in enumerate(st1.ids)}
            w_cfg = {i: w_all[where[i]] for i in ids}

    B = max(1, args.bin)
    nb = len(ids) // B
    ids = ids[:nb * B]
    n_i, n_j, n_x, nT, ntau = len(sink_ops), len(src_ops), len(ins), len(Ts), max(Ts) + 1
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    t_start = last = time.time()
    with h5py.File(h5in, "r") as fin, h5py.File(tmp, "w") as fo:
        a = fo.attrs
        a.update(dict(stage="three", VERSION=VERSION, name=name, Nt=Nt, Nx=Nx, beta=beta, delta=delta,
                      mu=float(sysyml.get("mu", 0.0)), sources=np.array(sources), m=m, bin=B, n_bins=nb,
                      n_configs=nb * B, sink=args.sink, source=args.source, T=np.array(Ts),
                      T_kappa=np.array(Ts) * delta, ops_file=os.path.abspath(args.ops), input_h5=os.path.abspath(h5in),
                      weights_from=wfrom, input_yml_text=yml_text, measured_m=Nx,
                      insertion=("projected onto the operator window" if args.project_insertion else "all orbitals"),
                      created=datetime.datetime.now().isoformat(timespec="seconds")))
        if length_unit is not None:
            a["length_unit_angstrom"] = length_unit
        fo["insertions/names"] = np.array([n for n, _, _ in ins], dtype=h5py.string_dtype())
        fo["insertions/site"] = np.array([A for _, A, _ in ins])
        fo["insertions/window"] = np.array(xs)            # on the measured orbitals V @ R (the set's m first)
        fo["insertions/const"] = np.array(consts)
        fo["sink/labels"] = np.array(sink_labels, dtype=h5py.string_dtype())
        fo["source/labels"] = np.array(src_labels, dtype=h5py.string_dtype())
        dtype_w = complex if (w_cfg is not None and np.iscomplexobj(next(iter(w_cfg.values())))) else float
        d = dict(weights=fo.create_dataset("weights", (nb,), dtype_w),
                 first=fo.create_dataset("config/first_id", (nb,), np.int64),
                 C3=fo.create_dataset("correlator", (nb, n_i, n_x, n_j, nT, ntau), complex),
                 XO=fo.create_dataset("insertion_source", (nb, n_x, n_j, nT, ntau), complex),
                 oi=fo.create_dataset("sink_expectation", (nb, n_i), complex),
                 oj=fo.create_dataset("source_expectation", (nb, n_j), complex),
                 ox=fo.create_dataset("insertion_expectation", (nb, n_x), complex))
        chain = fin[f"{name}/markovChain"]
        for b in range(nb):
            acc = dict(C3=0.0, XO=0.0, oi=0.0, oj=0.0, ox=0.0)
            wsum = 0.0
            for i in ids[b * B:(b + 1) * B]:
                F, Bk, E = rw.blocks(chain[f"{i}/propagator/eigenbasis/particle"], sources, Nt)
                if wfrom == "window":
                    w = rw.window_bridge_weight(E, V, *bridge_set)
                else:
                    w = 1.0 if w_cfg is None else w_cfg[i]
                if R is not None:
                    F, Bk, E = wn.rotate_blocks(R, F, Bk, E)
                wsum = wsum + w
                acc["C3"] = acc["C3"] + w * wn.correlator3(plan, F, Bk, E, sources, Ts, xs, consts)
                acc["XO"] = acc["XO"] + w * wn.correlator3(plan_vac, F, Bk, E, sources, Ts, xs, consts)[0]
                Em = E[:, :m, :m]
                acc["oi"] = acc["oi"] + w * wn.one_point(sink_ops, Em)[0].mean(axis=-1)
                acc["oj"] = acc["oj"] + w * wn.one_point(src_ops, Em)[1].mean(axis=-1)
                acc["ox"] = acc["ox"] + w * insertion_expectation(xs, consts, E)
            d["weights"][b] = wsum / B
            d["first"][b] = ids[b * B]
            for k in ("C3", "XO", "oi", "oj", "ox"):
                d[k][b] = acc[k] / B
            if time.time() - last > 60 or b == nb - 1:
                last = time.time()
                print(f"  bin {b + 1}/{nb} ({(b + 1) * B} configurations, {time.time() - t_start:.0f} s)", flush=True)
    os.replace(tmp, out)
    print(f"wrote {out}: {nb} bins of {B}, {n_i} x {n_x} x {n_j} three-point functions, T = {Ts} slices")
    return 0


if __name__ == "__main__":
    sys.exit(main())

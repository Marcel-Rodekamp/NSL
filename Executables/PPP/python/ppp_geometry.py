#!/usr/bin/env python3
"""Ideal geometries (benzenoids, polyenes, pi-stacks of them) and NSL yml files for PPP simulations.

Positions are in units of `length unit` (1.4 Angstrom by default), with unit bond length; energies in units of the
hopping energy kappa (`--kappa-eV`, 2.4 eV by default).

    python ppp_geometry.py perylene --beta 10 --Nt 40 -o perylene.yml
    python ppp_geometry.py octatetraene --double-bond-hopping 1.0833 --single-bond-hopping 0.9167 ...
    python ppp_geometry.py butadiene --layers 2 --layer-distance 3.5 --interlayer-hopping 0.125 ...

Benzenoids are built from regular hexagons on a honeycomb lattice. Hexagons are flat-topped (vertices at angles
60k deg); neighbouring hexagon centres sit sqrt(3) apart in the directions 30+60k deg. Every bond gets `--hopping`.
Bonds that join two fused units without belonging to a second ring (in perylene: the two inter-naphthalene "bridge"
bonds) can be given a different value via `--bridge-hopping`; they are marked in the yml file so that they can also
be edited by hand.

Polyenes (`polyene<N>` or butadiene, hexatriene, octatetraene, decapentaene, dodecahexaene, tetradecaheptaene) are
all-trans zigzag chains: bonds at +-30 deg to the chain axis (Barford, Bursill & Lavrentiev 2001). Bonds 0-1, 2-3, ...
are double bonds (`--double-bond-hopping`), the others single bonds (`--single-bond-hopping`); both default to
`--hopping`.

pi-stacks (`--layers L`): L copies of the molecule `--layer-distance` Angstrom apart along z, each shifted by `--slip`
(dx dy, length units) relative to the one below. Sites of neighbouring layers whose in-plane positions coincide get
the hop `--interlayer-hopping` (eclipsed, on-top hops only). With on-top hops only the stack stays bipartite (the
second layer's sublattices swap), so it stays sign-free at mu = 0; further-neighbour interlayer hops would break that.

HMC extras: `--bridge` writes the multi-slice bridge (`--bridge-theta`, default 0.9 pi; `--bridge-slice`, default all),
`--mode-flips N` the mode flips. The default theta was pi/2 until 2026-12-07; 0.9 pi gave the four-field correlators of
the singlet-fission validation (8-site polyenes and a pi-dimer, beta kappa = 8 and 24) lighter tails and 0.5-0.8x the
errors at the same cost (NSL-notes, deck 10, "Bridge scan").
Measurements: `--measure spatial eigenbasis` and `--eigenvalue-indices all` (or a list, or `--fermi-window B A`) for
the multi-fermion correlators of ppp_reduce_wick.py.
"""

import argparse
import math
import re
import sys

import numpy as np

# hexagon centres (in units of the neighbour direction index k: angle 30+60k deg)
MOLECULES = {
    "benzene":     [()],
    "naphthalene": [(), (0,)],
    "anthracene":  [(), (0,), (0, 0)],
    "tetracene":   [(), (0,), (0, 0), (0, 0, 0)],
    "pentacene":   [(), (0,), (0, 0), (0, 0, 0), (0, 0, 0, 0)],
    "pyrene":      [(), (0,), (1,), (0, 1)],
    # central ring fused to two naphthalene units (rings at +-30 deg and 150/210 deg)
    "perylene":    [(), (0,), (5,), (2,), (3,)],
    "coronene":    [()] + [(k,) for k in range(6)],
}

# rotation (degrees) after building, so that the long axis lies along x (the acenes are fused along 30 deg); dipole
# components and sector labels then follow the molecular axes. Anthracene keeps its historical orientation.
ROTATE = {"tetracene": -30.0, "pentacene": -30.0}

POLYENES = {"butadiene": 4, "hexatriene": 6, "octatetraene": 8, "decapentaene": 10, "dodecahexaene": 12,
            "tetradecaheptaene": 14}


def hexagon_centres(name):
    steps = MOLECULES[name]
    dirs = [np.sqrt(3) * np.array([np.cos(np.pi/6 + np.pi/3*k), np.sin(np.pi/6 + np.pi/3*k)]) for k in range(6)]
    return [sum((dirs[k] for k in path), np.zeros(2)) for path in steps]


def build(name):
    """Returns positions (N,2), bonds [(i,j)], rings [[site ids]] for a benzenoid."""
    centres = hexagon_centres(name)
    key = lambda v: (round(float(v[0]), 6), round(float(v[1]), 6))
    sites, index, rings = [], {}, []
    for c in centres:
        ring = []
        for k in range(6):
            v = c + np.array([np.cos(np.pi/3*k), np.sin(np.pi/3*k)])
            kv = key(v)
            if kv not in index:
                index[kv] = len(sites)
                sites.append(v)
            ring.append(index[kv])
        rings.append(ring)
    pos = np.array(sites)
    if name in ROTATE:
        a = np.radians(ROTATE[name])
        pos = pos @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    # canonical site order: by x, then y (keeps output stable)
    order = np.lexsort((np.round(pos[:, 1], 6), np.round(pos[:, 0], 6)))
    relabel = {int(old): new for new, old in enumerate(order)}
    pos = pos[order]
    rings = [[relabel[s] for s in r] for r in rings]
    bonds = sorted({tuple(sorted((r[k], r[(k+1) % 6]))) for r in rings for k in range(6)})
    return pos, bonds, rings


def polyene_length(name):
    """number of sites of a polyene name (polyene<N> or a trivial name), None for other molecules"""
    if name in POLYENES:
        return POLYENES[name]
    m = re.fullmatch(r"polyene(\d+)", name)
    return int(m.group(1)) if m else None


def polyene(N):
    """all-trans zigzag chain of N sites, unit bonds at +-30 deg to the x axis: positions (N, 2), bonds, kinds
    ('double' for bonds 0-1, 2-3, ..., 'single' otherwise)"""
    pos = np.array([[np.sqrt(3) / 2 * n, 0.5 * (n % 2)] for n in range(N)])
    pos -= pos.mean(axis=0)
    bonds = [(i, i + 1) for i in range(N - 1)]
    kinds = ["double" if i % 2 == 0 else "single" for i in range(N - 1)]
    return pos, bonds, kinds


def bridge_bonds(bonds, rings, n):
    """Bonds between two 3-coordinated sites that belong to a single ring."""
    degree = np.zeros(n, int)
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1
    ring_count = {b: 0 for b in bonds}
    for r in rings:
        for k in range(6):
            ring_count[tuple(sorted((r[k], r[(k+1) % 6])))] += 1
    return [b for b in bonds if degree[b[0]] == 3 and degree[b[1]] == 3 and ring_count[b] == 1]


def is_bipartite(n, bonds):
    colour = -np.ones(n, int)
    adj = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    for s in range(n):                      # every connected component (stacks without interlayer hops)
        if colour[s] >= 0:
            continue
        colour[s] = 0
        stack = [s]
        while stack:
            i = stack.pop()
            for j in adj[i]:
                if colour[j] < 0:
                    colour[j] = 1 - colour[i]
                    stack.append(j)
                elif colour[j] == colour[i]:
                    return False
    return True


def stack(pos, bonds, hopping, notes, layers, distance, slip, t_perp, tol=1e-6):
    """L layers of a planar molecule (pos (N, 2), in length units) along z: positions (L N, 3), bonds, hopping and
    notes, with on-top interlayer hops t_perp between sites of neighbouring layers at the same in-plane position"""
    n = len(pos)
    P, B, H, Nn = [], list(bonds), list(hopping), list(notes)
    for layer in range(layers):
        shift = layer * np.asarray(slip, float)
        P.append(np.column_stack([pos + shift, np.full(n, layer * distance)]))
        if layer:
            B += [(i + layer * n, j + layer * n) for i, j in bonds]
            H += list(hopping)
            Nn += list(notes)
    P = np.vstack(P)
    for layer in range(layers - 1):
        if t_perp == 0:
            break
        for i in range(n):
            a = layer * n + i
            for j in range(n):
                b = (layer + 1) * n + j
                if np.linalg.norm(P[a, :2] - P[b, :2]) < tol:
                    B.append((a, b))
                    H.append(t_perp)
                    Nn.append(f"interlayer {layer}-{layer + 1}")
    return P, B, H, Nn


def structure(name, args):
    """dict(pos (N, 3), bonds, hopping, notes, description) for the molecule and the stacking options"""
    N = polyene_length(name)
    if N is not None:
        pos, bonds, kinds = polyene(N)
        hd = args.hopping if args.double_bond_hopping is None else args.double_bond_hopping
        hs = args.hopping if args.single_bond_hopping is None else args.single_bond_hopping
        hopping = [hd if k == "double" else hs for k in kinds]
        notes = [f"{k} bond" if hd != hs else "" for k in kinds]
        desc = f"all-trans polyene, {N} sites, zigzag bonds at 30 deg, double/single bond hopping {hd:g}/{hs:g}"
    elif name in MOLECULES:
        pos, bonds, rings = build(name)
        bridges = set(bridge_bonds(bonds, rings, len(pos)))
        bh = args.hopping if args.bridge_hopping is None else args.bridge_hopping
        hopping = [bh if b in bridges else args.hopping for b in bonds]
        notes = ["inter-naphthalene bridge bond" if b in bridges else "" for b in bonds]
        desc = f"benzenoid, {len(rings)} rings, ideal honeycomb geometry"
    else:
        raise SystemExit(f"unknown molecule {name}: one of {sorted(MOLECULES) + sorted(POLYENES)} or polyene<N>")
    layers = max(1, args.layers)
    P, B, H, Nn = stack(pos, bonds, hopping, notes, layers, args.layer_distance / args.length_unit,
                        args.slip, args.interlayer_hopping)
    if layers > 1:
        desc += (f"; {layers} layers {args.layer_distance:g} Angstrom apart, slip {args.slip[0]:g} {args.slip[1]:g},"
                 f" on-top interlayer hopping {args.interlayer_hopping:g}")
    return dict(pos=P, bonds=B, hopping=H, notes=Nn, description=desc)


def _measure_types(args):
    types = list(dict.fromkeys(args.measure))
    return types[0] if len(types) == 1 else "[" + ", ".join(types) + "]"


def yml_text(name, args):
    st = structure(name, args)
    pos, bonds, hopping, notes = st["pos"], st["bonds"], st["hopping"], st["notes"]
    n = len(pos)
    U = args.U_eV / args.kappa_eV
    layers = max(1, args.layers)
    tag = name if layers == 1 else f"{name}_x{layers}"
    h5 = args.h5file or f"{tag}_b{args.beta:g}_Nt{args.Nt}.h5"

    lines = [
        f"# {tag}: {n} sites, {len(bonds)} bonds, bipartite={is_bipartite(n, bonds)}",
        f"# {st['description']}",
        f"# positions in units of the length unit ({args.length_unit} Angstrom), bond length 1",
        f"# energies in units of kappa = {args.kappa_eV} eV: U = {args.U_eV} eV / kappa = {U:.12g}",
        "",
        "system:",
        f"  name: {tag}",
        f"  nions: {n}",
        f"  Nt: {args.Nt}",
        f"  beta: {args.beta:g}",
        f"  U: {U:.17g}",
        "  mu: 0",
        "  offset: 0",
        "  positions:",
    ]
    lines += [f"  - [{x:.10f}, {y:.10f}, {z:.10f}]" for x, y, z in pos]
    lines += ["  adjacency:"]
    lines += [f"  - [{i}, {j}]" for i, j in bonds]
    lines += ["  hopping:"]
    for h, note in zip(hopping, notes):
        s = f"{h:.12g}"
        s = s if float(s) == h else repr(float(h))           # full precision when 12 digits do not round-trip
        lines.append(f"  - {s}" + (f"   # {note}" if note else ""))
    lines += [
        "",
        "PPP:",
        f"  form: {args.form}            # ohno | mataga-nishimoto | onsite | explicit",
        f"  hopping energy: {args.kappa_eV}   # kappa in eV",
        f"  length unit: {args.length_unit}      # Angstrom",
        f"  dielectric: {args.dielectric}",
    ]
    if args.e2 is not None:
        lines.append(f"  e2: {args.e2!r}               # e^2/(4 pi eps0) in eV Angstrom")
    lines += [
        "",
        "HMC:",
        f"  autotune: {'true' if args.autotune else 'false'}   # true: thermalize, tune Nmd and produce in one run; false: fixed Nmd",
        f"  start: {args.start or ('cold' if (args.fourier_acceleration or args.autotune) else 'gaussian')}"
        + "      # cold (phi = 0; default except for a plain leapfrog run) or gaussian (sample of the gauge action)",
        f"  seed: {args.seed}",
        f"  Ntherm: {args.Ntherm}",
        f"  Nconf: {args.Nconf}",
        f"  save frequency: {args.save_frequency}",
        f"  Nradial: {args.Nradial}",
        (f"  radial scale: {args.radial_scale!r}" if args.radial_scale is not None
         else f"  radial scale: {1.0 / math.sqrt(args.Nt * n)!r}   # 1/sqrt(Nt*Nx) = 1/sqrt({args.Nt}*{n})"),
        "  Nhmc: 1",
    ]
    if args.bridge:
        lines += ["  bridge:                       # multi-slice bridge link; the analysis reweights by 1/Lambda",
                  f"    theta: {args.bridge_theta!r}",
                  f"    slice: {args.bridge_slice}"]
    if args.mode_flips:
        lines.append(f"  mode flips: {args.mode_flips}")
    lines += [
        "",
        "Leapfrog:",
        f"  trajectory length: {args.trajectory_length!r}",
        f"  Fourier acceleration: {'true' if args.fourier_acceleration else 'false'}"
        + "   # exact Fourier acceleration (see README); false: unit-mass leapfrog",
        f"  Nmd: {args.Nmd}" + ("            # starting value of the tuning" if args.autotune else ""),
        "",
        "stability: QR",
        "",
        "measurements:                     # Executables/Hubbard/propagator",
        "  basis: charge                   # PPP ensembles exist only in the charge basis",
        f"  type: {_measure_types(args)}" + "   # spatial | momentum | eigenbasis | both, or a list",
        f"  Number Time Sources: {args.time_sources}",
    ]
    if "eigenbasis" in args.measure:
        if args.eigenvalue_indices is not None:
            idx = list(range(n)) if args.eigenvalue_indices == ["all"] else [int(x) for x in args.eigenvalue_indices]
            lines.append(f"  eigenvalueIndices: [{', '.join(map(str, idx))}]"
                         + ("   # every hopping eigenvector" if len(idx) == n else ""))
        else:
            b, a = args.fermi_window
            lines.append(f"  fermiWindow: {{below: {b}, above: {a}}}")
    lines += [
        "",
        "fileIO:",
        f"  h5file: {h5}",
        "",
    ]
    return "\n".join(lines)


def molecule_name(s):
    if s in MOLECULES or polyene_length(s) is not None:
        return s
    raise argparse.ArgumentTypeError(f"{s}: one of {sorted(MOLECULES) + sorted(POLYENES)} or polyene<N>")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("molecule", type=molecule_name,
                   help=f"one of {', '.join(sorted(MOLECULES) + sorted(POLYENES))}, or polyene<N>")
    p.add_argument("-o", "--output", help="yml file to write (default: stdout)")
    p.add_argument("--beta", type=float, default=4.0, help="inverse temperature in units of 1/kappa")
    p.add_argument("--Nt", type=int, default=16)
    p.add_argument("--kappa-eV", "--t-eV", dest="kappa_eV", type=float, default=2.4, help="hopping energy kappa in eV")
    p.add_argument("--U-eV", type=float, default=8.0, help="on-site interaction in eV")
    p.add_argument("--form", default="ohno")
    p.add_argument("--dielectric", type=float, default=2.0)
    p.add_argument("--e2", type=float, default=None, help="e^2/(4 pi eps0) in eV Angstrom (default: NSL's 14.399645)")
    p.add_argument("--length-unit", type=float, default=1.4, help="bond length in Angstrom")
    p.add_argument("--hopping", type=float, default=1.0, help="hopping of every bond (units of kappa)")
    p.add_argument("--bridge-hopping", type=float, default=None,
                   help="benzenoids: hopping of bridge bonds (default: same as --hopping)")
    p.add_argument("--double-bond-hopping", type=float, default=None, help="polyenes (default: --hopping)")
    p.add_argument("--single-bond-hopping", type=float, default=None, help="polyenes (default: --hopping)")
    p.add_argument("--layers", type=int, default=1, help="pi-stack of this many copies along z")
    p.add_argument("--layer-distance", type=float, default=3.5, help="Angstrom")
    p.add_argument("--slip", type=float, nargs=2, default=(0.0, 0.0), help="in-plane shift per layer (length units)")
    p.add_argument("--interlayer-hopping", type=float, default=0.0, help="on-top interlayer hop (units of kappa)")
    p.add_argument("--autotune", action="store_true", help="write `HMC: autotune: true` (tune Nmd in the run)")
    p.add_argument("--start", choices=["cold", "gaussian"], default=None,
                   help="starting field (default: cold, phi = 0; gaussian for a plain run with the leapfrog)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--Ntherm", type=int, default=200)
    p.add_argument("--Nconf", type=int, default=2000)
    p.add_argument("--save-frequency", type=int, default=1)
    p.add_argument("--Nmd", type=int, default=10)
    p.add_argument("--fourier-acceleration", action=argparse.BooleanOptionalAction, default=True,
                   help="exact Fourier acceleration (default); --no-fourier-acceleration: unit-mass leapfrog")
    p.add_argument("--trajectory-length", type=float, default=None,
                   help="MD trajectory length (default: pi/2 with Fourier acceleration, else 1)")
    p.add_argument("--Nradial", type=int, default=1)
    p.add_argument("--radial-scale", type=float, default=None, help="default: 1/sqrt(Nt*Nx) (arXiv:2504.01575)")
    p.add_argument("--bridge", action="store_true", help="multi-slice bridge link")
    p.add_argument("--bridge-theta", type=float, default=0.9 * math.pi,
                   help="bridge angle theta in radians (default 0.9 pi; 1/Lambda <= 1/cos^2(theta/2))")
    p.add_argument("--bridge-slice", default="all", help="bridge slice: a time slice or `all` (default)")
    p.add_argument("--mode-flips", type=int, default=0)
    p.add_argument("--measure", nargs="+", default=["spatial"], choices=["spatial", "momentum", "eigenbasis", "both"])
    p.add_argument("--eigenvalue-indices", nargs="+", default=None, help="eigenbasis window: `all` or positions")
    p.add_argument("--fermi-window", type=int, nargs=2, default=(1, 0), metavar=("BELOW", "ABOVE"))
    p.add_argument("--time-sources", type=int, default=4)
    p.add_argument("--h5file", default=None)
    args = p.parse_args(argv)
    if args.trajectory_length is None:
        args.trajectory_length = math.pi/2 if args.fourier_acceleration else 1.0

    text = yml_text(args.molecule, args)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

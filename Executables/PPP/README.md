# PPP simulations with NSL

## Model and conventions

```text
H = - Σ_{xy,σ} κ_xy c†_xσ c_yσ  +  ½ Σ_xy V_xy q_x q_y ,      q_x = n_x↑ + n_x↓ − 1 ,   V_xx = U
```

Energies are in units of the hopping energy `t` (`PPP: hopping energy`, in eV), so
`system: U`, `system: beta` (in 1/t) and the hopping list are dimensionless as for the
Hubbard runs. Site positions are in units of `PPP: length unit` (Å).

The interaction is decoupled in the **charge** channel on every time slice,
`S[φ] = ½ Σ_t φ_tᵀ (δV)⁻¹ φ_t` with `δ = β/Nt`
(`NSL::Action::PPPGaugeAction`), and the fermions use the charge-basis matrix
`NSL::FermionMatrix::HubbardExp` (field enters as `exp(±iφ)`). The spin-basis matrix
(`exp(±φ)`) cannot be used: with this gauge action it would simulate
`−½ Σ V_xy s_x s_y`, which agrees with PPP only for the on-site term
(details in [spin_basis_note.md](spin_basis_note.md)).
`V` must be positive definite; the action checks this.

## Interaction (`PPP` block of the yml file)

```yaml
PPP:
  form: ohno            # ohno | mataga-nishimoto | onsite | explicit
  hopping energy: 2.4   # t in eV                       (default 2.7)
  length unit: 1.4      # Angstrom per position unit    (default 1.4)
  dielectric: 2.0       # ε, applied to x ≠ y           (default 1.0)
  # e2: 14.399645       # e²/4πε0 in eV Å
  # V: [[...], ...]     # form: explicit only — nions × nions, units of t
```

With `r` the distance in Å and `U` in eV (all converted back to units of t):

| form               | `V_xy`, x ≠ y              |
|--------------------|----------------------------|
| `ohno`             | `U / sqrt(1 + (U ε r/e²)²)`|
| `mataga-nishimoto` | `U / (1 + U ε r/e²)`       |
| `onsite`           | `0` (Hubbard model)        |
| `explicit`         | given matrix               |

Both distance-dependent forms approach `e²/(ε r)` at large `r`. The code lives in
`src/NSL/Action/Implementations/PPP_Interaction.tpp`.

## Running

Inputs are in `yml/`; new molecules (ideal benzenoid geometries, per-bond hopping
lists) can be generated with `python/ppp_geometry.py`, e.g.

```sh
python python/ppp_geometry.py perylene --beta 40 --Nt 160 --autotune -o perylene_b40.yml
python python/ppp_geometry.py perylene --bridge-hopping 0.9 ...   # rescale the 2 inter-naphthalene bonds
```

`<build>` below is the build directory, `build/` if you follow *Build on macOS with Homebrew
(tested)* in the top-level [README](../../README.md).

* **Autotuned production run** (`HMC: autotune: true`): one run thermalizes (from φ = 0 by
  default, `HMC: start: cold`), tunes the number of MD steps on the thermalized chain and
  generates the chain; see *Autotuner* in the top-level [README](../../README.md).
  `<build>/Executables/PPP/autotune_RadialMCMC_PPP --file yml/perylene.yml`
  (the legacy `python autotuner8/autotuner.py <yml> <executable>` still works).
* **Plain run** (`HMC: autotune: false`): uses `Leapfrog: Nmd`, `HMC: Ntherm`, `HMC: Nconf`
  and the optional `HMC: seed`; rerunning on an existing h5 file extends the chain.
  `<build>/Executables/PPP/autotune_RadialMCMC_PPP --file yml/naphthalene_benchmark.yml`
* **Stopping before the walltime**: all of the above stop safely on SIGUSR1 (after the current
  trajectory or component) and SIGTERM, with exit code 75; the same command continues the run, a
  thermalization stopped by SIGUSR1 included. See *Stopping runs safely* in the top-level
  [README](../../README.md) (`#SBATCH --signal=USR1@600`).
* **Measurements**: `<build>/Executables/Hubbard/propagator --file <yml> [--config N]`, with
  `measurements: basis: charge` (required; PPP ensembles exist only in the charge basis) and
  `type:` one of `spatial`, `momentum`, `eigenbasis` or a list of them (`both` = spatial and
  momentum; default: momentum if `wallSources` are given, eigenbasis if `fermiWindow` or
  `eigenvalueIndices` are given, otherwise spatial). `--config N` starts at configuration N;
  `--overwrite` recomputes existing results (the ensemble itself is never modified). Propagators
  are always measured with QR stabilization: the SVD path loses accuracy at low temperature
  (6e-4 relative error for benzene at β = 20). Position-space propagators are stored as

  ```text
  <name>/markovChain/<n>/propagator/spatial/{particle,hole}/invM[t,<s>]   (Nt, Nx, Nx)
  <name>/markovChain/<n>/propagator/spatial/{particle,hole}/invM[<s>,t]
  <name>/markovChain/<n>/propagator/spatial/{particle,hole}/invM[t,t]
  ```

  for `Number Time Sources` source times s, and the free theory (phi = 0, s = 0) in
  `<name>/NonInteracting/propagator/spatial/...`. Momentum-projected propagators go to
  `.../propagator/momentum/<species>/invM[...]/<kSink>-<kSrc>` (all pairs of the wall sources,
  each followed by its complex conjugate) and `.../propagator/momentum/<species>/Q`
  (1/Nt sum_t Tr invM[t,t]), with the sources used in `<name>/Meta/propagator/momentum/wallSources`.
  The `eigenbasis` block holds the propagators projected on eigenvectors of the hopping matrix,
  `.../propagator/eigenbasis/<species>/invM[...]` of shape (Nt, m, m) and `.../Q`. The m vectors
  are selected around the Fermi level of the non-interacting filling, `fermiWindow: {below: 1,
  above: 0}` (default: HOMO-1, HOMO and LUMO with their degenerate partners), or by
  `eigenvalueIndices: [...]` (positions in ascending single-particle energy
  eps = -(lambda + mu)); the selection and the vectors are recorded in
  `<name>/Meta/propagator/eigenbasis` and reused on later runs. Charge and spin basis measure the
  same quantities; see `Executables/Hubbard/propagator.cpp`. (Eigenbasis projection, GPU-safe
  stabilization and the memory setting for long runs come from Petar Sinilkov's
  `fix/spin-projection`.)
  `python/ppp_compare.py` and `python/ppp_autocorr.py` read this layout and the older one
  (`propagator/{particle,hole}/...`, from the former `propagatorChargeBasis`).
* **Runs at `mu ≠ 0` or with an `offset`**: the action is complex and the HMC samples `e^{-Re S}`.
  The reductions (`python/ppp_reduce.py`, `python/ppp_reduce2.py`, and `measure_PPP` on the fly)
  multiply every configuration by its phase `e^{-i Im S}` and store complex `weights`;
  `python/ppp_analysis.py` forms `<O> = Σ(wO)/Σw` before taking real parts, and the run table of
  `analysis/ppp_ensemble_analysis.ipynb` gives the average phase `<e^{-i Im S}>`. The hole propagators
  stay redundant, because both spins see the same field and `mu`. Stage 2 still needs `mu = 0`. The bridge link
  (`HMC: bridge:`, bipartite lattice) works here too: its ratios then come from the complex density, the bound
  `1/Λ ≤ 1/cos²(θ/2)` still holds, and the weights are `e^{-i Im S}/Λ` with the phase of the unshifted field
  (`ppp_reduce.target_phase`), which keeps the quadratic observables at finite variance.
* **Imaginary chemical potential**: `system: imaginary mu: x` sets `mu + i x`. The imaginary part is a constant real
  shift of the field in the fermion matrices, so the action stays real and there is no phase (and no sign problem).
  Expectation values are complex, though: those odd under charge conjugation are imaginary, e.g. `<Q>`; use
  `ppp_analysis` `equaltime(binsize, real=False)`. They are periodic in `x` with period `2π/β`. The fermions see the
  real field `φ + δx`, so where the determinant has sign regions (e.g. a 4-site ring) plain HMC stays in one of them,
  as at `mu = 0`, and the results are biased: use the multi-slice bridge (and mode flips). Worked example:
  [Imaginary chemical potential: a worked example](#imaginary-chemical-potential-a-worked-example).
* **Multi-fermion correlators** (`python/ppp_wickn.py`, `python/ppp_reduce_wick.py`): correlator matrices
  `<O_i(s+τ) O_j^+(s)>` of operators with any number of fermion fields on a window of hopping eigenvectors:
  one-body, excitons and pairs of definite spin, trions (`S = 1/2, 3/2`), triplet pairs (`¹TT`, `³TT`, `⁵TT`),
  charged sectors, and their charge-conjugation images. Per configuration each term is a product of two
  determinants (one per spin) of window-projected propagators, so no full propagator is stored:
  1. measure `type: eigenbasis` with `fermiWindow` or `eigenvalueIndices` (`Executables/Hubbard/propagator`,
     also on the stored fields of an existing ensemble);
  2. build an operator set with the builders of `ppp_wickn` and `ppp_wickn.save_operator_set`;
  3. `python ppp_reduce_wick.py run.yml --ops ops.h5 --stage1 reduced/run.h5 --bin B` (stage-1 file for the
     bridge-link and phase weights);
  4. `ppp_analysis.WickChain` and `wick_bins` give reweighted pseudo-bins for the GEVP.

  Values are full correlators, operator-ordered at `τ = 0`, with the antiperiodic sign applied to odd operators whose
  sink wraps around `β`. Unlike stage 2 there is no restriction to `mu = 0`; only the charge-conjugation map needs a
  bipartite lattice at `mu = 0`. `python/test_ppp_wickn.py` checks every formula against exact Fock-space traces
  (1 to 5 fields, wrapped sinks, complex windows and fields), the spin-tensor property of the builders, agreement with
  `ppp_wick`, and charge conjugation.

The meta data of an ensemble contains the interaction (`<name>/Meta/PPP/{form,V,...}`).

Slides explaining these changes, the spin-basis restriction, the ED benchmarks, exact Fourier
acceleration and the bugs fixed along the way are research notes, kept in a separate repository
(`NSL-notes`), not in NSL.

## Imaginary chemical potential: a worked example

`system: imaginary mu: x` runs at the chemical potential `mu + i x`. In the charge basis the imaginary part is a
constant real shift of the field, `φ → φ + δx`, in both fermion matrices: the action stays real and there is no
sign problem. Only `θ = β x` matters, and every result is periodic in `θ` with period `2π`. With
`Q = N − Nx` and `Z(θ) = Σ_Q Z_Q e^{iθQ}` (`Z_Q`: the partition function of the states of charge `Q`),

```text
<Q>(θ) = i Im<Q>(θ),   Im<Q>(θ) = 2 Σ_{q≥1} q Z_q sin qθ / (Z_0 + 2 Σ_{q≥1} Z_q cos qθ)      (Z_{-Q} = Z_Q)
```

so `<Q>` is imaginary, odd about `θ = π`, and zero at `θ = 0` and `π`: checks that need no exact answer. A scan over
`θ` gives `Z(θ)`, hence the charge distribution `P(Q) = Z_Q/Z` and the charge gap (the analysis is in `NSL-notes`).

**Bridge and mode flips.** The fermions see the real field `φ + δx`. Where `det M_p` has sign regions, plain HMC
stays in the region it starts in, as at `mu = 0`, and the results are wrong (on the 4-site ring, chains in different
regions disagree by up to `χ²/dof = 110`). Two `HMC` options fix this; the honeycomb runs (18 and 72 sites) and the
ring used both:

```yaml
HMC:
  mode flips: 4                 # Metropolis flips per update, after the radial updates (src/NSL/MarkovChain/modeFlip.tpp)
  bridge:                       # bridge link (src/NSL/MarkovChain/bridgeLink.tpp); needs a bipartite lattice
    theta: 1.5707963267948966   # [pi/2]
    slice: all                  # multi-slice bridge; or one time slice b [0]
```

* The **bridge link** samples a weight without zeros where `det M_p` vanishes, so the chain crosses between sign
  regions. Measurements are reweighted by `1/Λ ≤ 1/cos²(θ_bridge/2)` (2 at `π/2`): `ppp_reduce.py` and `measure_PPP`
  store the weights, and every accessor of `python/ppp_analysis.py` applies them. At an imaginary `mu` the bridge uses
  its complex-action ratios automatically. The settings are written to `<name>/Meta/bridge`, and a chain must be
  continued with the same ones.
* **Mode flips** reverse one mode of the field on all time slices, a large move that changes the sign region often.
  The modes are the eigenvectors of `V`; for the Hubbard model (`V = U·1`) they are the sites. They are exact
  Metropolis updates: no reweighting.

**The example**, `yml/dimer_imaginary_mu.yml`: two sites, `U = κ = 1`, `β = 4`, `Nt = 16`, `θ = π/2`, with the
bridge and mode flips (on two sites plain HMC agrees with exact too; the input carries over to larger lattices).
In a run directory, with `<NSL>` the source and `<build>` the build directory:

```sh
cp <NSL>/Executables/PPP/yml/dimer_imaginary_mu.yml .
<build>/Executables/PPP/autotune_RadialMCMC_PPP --file dimer_imaginary_mu.yml                  # the chain
python <NSL>/Executables/PPP/python/ppp_reduce.py dimer_imaginary_mu.yml --skeleton --bin 100  # empty reduced/dimer_imaginary_mu.h5
<build>/Executables/PPP/measure_PPP --file dimer_imaginary_mu.yml                              # fills it, bins of 100
```

```python
import sys
sys.path.insert(0, "<NSL>/Executables/PPP/python")
import numpy as np
import ppp_analysis as pa

run = pa.Run("dimer", ["reduced/dimer_imaginary_mu.h5"])                  # several chains: a list of files
G = run.equaltime(100, real=False)[0]          # bins of <c_x c_y^+>, (nbins, Nx, Nx), reweighted by 1/Lambda
Q = np.sum(1 - 2 * np.diagonal(G, axis1=1, axis2=2), axis=1)               # Q = N - Nx per bin (both spins)
print(Q.mean(), pa.jk_error(pa.jackknife(Q).imag))
```

It prints `<Q>` (complex) and the error of `Im<Q>`. With the seed of the file we got `Im<Q> = 0.0536(15)`, `Re<Q>` zero
to rounding; exact (same `Nt`): `0.05585`. Two more runs, another seed and `θ = 3π/2` (`<Q>` is odd about `π`), gave
`0.0572(13)` and `−0.0535(13)`. The bridge weights `1/Λ` lay between 1.5 and 1.65, and 45 % of the mode flips were
accepted. The chain takes about a minute on one core, the measurement a few seconds.

**Exact answer on two sites**, for checks at any `β`, `θ` (the transfer matrix `W = e^{δK} e^{−δU/2 Σ q²}` of the
simulation, so at the same `Nt`; `κ` the hopping):

```text
Z_0 = 3 + e^{−βU} + 2 e^{−βU/2} cosh βε,   Z_1 = 4 e^{−βU/2} cosh βκ,   Z_2 = e^{−βU}
cosh δε = cosh 2δκ · cosh(δU/2)        (δ → 0: ε = sqrt(U²/4 + 4κ²))
Im<Q>(θ) = (2 Z_1 sin θ + 4 Z_2 sin 2θ) / (Z_0 + 2 Z_1 cos θ + 2 Z_2 cos 2θ)
```

**A scan over θ.** One run per `θ_k = 2πk/24`, each with its own seed and file, e.g.

```sh
for k in $(seq 0 23); do
  x=$(python3 -c "import math; print(2 * math.pi * $k / 24 / 4)")      # imaginary mu = theta_k / beta, beta = 4
  sed -e "s/^  imaginary mu: .*/  imaginary mu: $x/" -e "s/^  seed: .*/  seed: $((4242 + k))/" \
      -e "s/dimer_imaginary_mu.h5/dimer_k$k.h5/" dimer_imaginary_mu.yml > dimer_k$k.yml
done
```

then the three steps above for each `dimer_k$k.yml`. Use several chains per point on larger lattices: their
agreement is the check that no chain is stuck.

## Exact Fourier acceleration

```yaml
Leapfrog:
  trajectory length: 1.5707963267948966   # pi/2
  Fourier acceleration: true   # default false: unit-mass leapfrog
  Nmd: 10
```

switches the molecular dynamics from the unit-mass leapfrog (`LeapfrogRealForce`) to
`NSL::Integrator::ExactFourierAcceleration`
(`src/NSL/Integrator/Impl/exactFourierAcceleration.tpp`, after J. Ostmeyer and
P. Buividovich, [arXiv:2404.09723](https://arxiv.org/abs/2404.09723)):

* the mass matrix is the gauge action's quadratic form, so the momenta are drawn from
  `p_t ~ N(0, (δV)⁻¹)` and `K = ½ Σ_t p_tᵀ (δV) p_t`;
* the gauge action is integrated exactly. Every mode of `φ` rotates with unit frequency,
  `φ → φ cos τ + δV p sin τ`, and only the fermion force is integrated numerically
  (`R(ε/2) K(ε) R(ε/2)`, i.e. `Nmd` fermion forces per trajectory instead of `Nmd+1`);
* without it the gauge modes oscillate with `ω_k = (δλ_k)^{-1/2}`, `λ_k` the eigenvalues
  of `V`. For perylene at `δ = 1/4` these range from 0.44 (uniform charge mode,
  `λ = 20.7`) to 2.15 (`λ = 0.87`): a trajectory of length 1 rotates the uniform mode by
  only 0.44 rad, while the step size is limited by the stiff staggered modes.
  "Uniform charge mode" (my label) is the field along the eigenvector `v_0` of `V` with the
  largest eigenvalue. `v_0` is 98.7 % the uniform vector, so this mode couples to the total
  charge; "staggered" modes alternate in sign between the sublattices. `a_k`, the
  observables in `python/ppp_autocorr.py`, are the time-summed field along `v_k`, normalized
  to unit variance for the gauge action alone.

`Nmd` counts steps as before and is tuned by `autotuner.py` in the same way (tested on
benzene); at equal acceptance it is about half the leapfrog value. The default leapfrog
path is unchanged (same random numbers, bit-identical chains). The integrator only evolves
the real part of `φ` and keeps a constant imaginary offset, like `LeapfrogRealForce`. It
also works for the Hubbard gauge action, with `A = 1/(δU)·1` passed as the mass matrix.

**Recommended: `Fourier acceleration: true` with `trajectory length: 1.5707963` (π/2)**, the
optimum for the Gaussian part (every gauge mode is rotated by exactly π/2). `yml/perylene.yml`
and `python/ppp_geometry.py` use this by default.

Benchmarks (2026-11-16, β = 20, Nt = 80, screened Ohno, Nradial = 1, Release build, 3–4
chains running in parallel on an Apple M-series laptop). Cost per independent sample is
2τ·(seconds per trajectory), where τ is the larger of the Γ-method and binned estimates of
the integrated autocorrelation time:

| molecule    | integrator, T, Nmd      | acceptance | s/traj | τ G(1–4) | cost G   | slowest observable, τ | cost slowest |
|-------------|-------------------------|------------|--------|----------|----------|-----------------------|--------------|
| naphthalene | leapfrog, 1, 7          | 0.78       | 0.048  | 4.8      | 0.45 s   | S_fermion, 13         | 1.27 s       |
| naphthalene | leapfrog, π/2, 10       | 0.74       | 0.063  | 3.0      | 0.38 s   | S_fermion, 18         | 2.3 s        |
| naphthalene | EFA, 1, 3               | 0.80       | 0.023  | 2.1      | 0.10 s   | a_6², 2.3             | 0.11 s       |
| naphthalene | **EFA, π/2, 5**         | 0.81       | 0.032  | 1.1      | 0.073 s  | a_9², 3.1             | 0.20 s       |
| perylene    | leapfrog, 1, 12         | 0.90       | 0.284  | 5.1      | 2.9 s    | a_0, 19               | 11.0 s       |
| perylene    | EFA, 1, 6               | 0.87       | 0.143  | 1.9      | 0.55 s   | S_fermion, 16         | 4.7 s        |
| perylene    | **EFA, π/2, 10**        | 0.92       | 0.226  | 0.74     | 0.33 s   | a_18², 2.4            | 1.07 s       |

With T = π/2, Fourier acceleration is 6–9 times cheaper per independent propagator sample
and 6–10 times cheaper for the slowest observable. With the leapfrog the uniform charge mode
`a_0` (largest eigenvalue of V) is slowest, as expected from `ω_0 = 0.44`. Second perylene
chains (different seed) gave τ G(1–4) = 0.9–1.0 for EFA T = 1 and 0.6–1.1 for EFA T = π/2,
so the two EFA trajectory lengths perform similarly per CPU second; π/2 decorrelates the
propagator fastest per trajectory. Plots: `figures/efa_autocorrelation_*.pdf`.

**Rare excursions, all integrators.** Occasionally a chain enters a region with a larger
fermion action (smaller |det M|) and stays there for a few hundred to ~2000 trajectories:
seen in both naphthalene leapfrog runs, in one of the two perylene EFA T = 1 chains (right
after thermalization, `S_fermion` ≈ 3–4 above its mean for ~2000 trajectories) and, weaker,
in one perylene EFA π/2 chain. These episodes give `S_fermion` a slow tail in its
autocorrelation that the automatic Γ window misses. For production: thermalize generously
(a few thousand trajectories are cheap with EFA), watch `S_fermion`, run several
independent chains and estimate errors with bins of ≥ 500 trajectories or from the spread
between chains.

Correctness: the naphthalene ensembles of all four integrators agree with exact
diagonalization (correlated χ² p = 0.19–0.50). For perylene (no exact result) the five
chains (leapfrog, 2× EFA T = 1, 2× EFA π/2, 5000 trajectories each) agree on the action
except the EFA T = 1 chain with the long early excursion; the propagators G(1–20) agree
with p = 0.02–0.35 using errors from 10 bins of 500. That is a somewhat larger spread than
those errors imply, consistent with the rare excursions above (and with 10-bin errors
being uncertain by ~25%). Unit tests: `Tests/Integrator/test_exactFourierAcceleration.cpp`
(exact free flow, reversibility, offset kept fixed, second order energy violation,
phase-space volume, momentum distribution).

**Disk space:** the spatial propagator measurement stores `invM[t,s]`, `invM[s,t]` and `invM[t,t]` for
every time source and species, about 8.6 MB per perylene configuration at Nt = 80 with 4
time sources (43 GB for 5000 configurations; naphthalene 2.1 MB). Plan storage accordingly,
or reduce `Number Time Sources`.

`python/ppp_autocorr.py run.yml [run.h5] --seconds-per-trajectory s` reports integrated
autocorrelation times of the action, of the field amplitudes `a_k` along the eigenvectors
of `V` and, if measured, of the propagator, from the Γ method (automatic windowing) and
from bin averages. A `!` marks observables whose binned estimate is much larger: the
automatic window misses rare long excursions, so use the larger value for error bars.

## Benchmarks against exact diagonalization

Integrating out φ slice by slice is exact, so the ensemble averages of the measured
`M⁻¹` equal the propagators of the transfer matrix `W = exp(δK̂) exp(−δH_V)` at the *same*
`Nt`; `python/ppp_ed.py` computes these exactly (no Trotter extrapolation needed).

```sh
python python/ppp_ed.py --self-test                 # checks the operator mapping against NSL's fermion matrix
python python/ppp_ed.py run.yml -o run_ed.h5        # dense (≤ 8 sites) or low-lying (larger) backend
python python/ppp_compare.py run.yml run.h5 run_ed.h5 --plot run.pdf
```

`ppp_compare.py` first checks NSL's measured `invM` against a dense inverse of the fermion
matrix for a few stored configurations, then compares the time-source averaged ensemble
propagators (binned jackknife errors) with the exact ones.

The benchmark inputs `yml/benzene_benchmark.yml` (β = 12) and
`yml/naphthalene_benchmark.yml` (β = 20, βΔ ≈ 90 with Δ the bandwidth) use a screened Ohno
interaction (t = 2.4 eV, U = 8 eV, ε = 2, bond length 1.4 Å): a standard parameter set for
π-conjugated hydrocarbons with sizeable long-range interactions (V_nn ≈ 0.54 U) and a
well-conditioned V (condition number ≈ 10–24 for these molecules), which keeps the HMC
efficient. Unit tests: `Tests/Action/test_PPPGaugeAction.cpp`.

Validation (2026-11-16, 10–20k configurations each): benzene β = 4 (Ohno and
Mataga–Nishimoto, two seeds each), benzene β = 12 and naphthalene β = 20 all agree with the
exact lattice propagators (correlated χ² p-values 0.27–0.73). The same data are
incompatible with the on-site-only (Hubbard) interaction (⟨z²⟩ ≈ 400–650), so the test
resolves the long-range part of V. The comparison plots and run settings are in
[figures/](figures/README.md).

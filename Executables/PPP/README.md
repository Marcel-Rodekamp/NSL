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
python python/ppp_geometry.py perylene --bridge --mode-flips 4 ...  # multi-slice bridge (theta 0.9 pi) + mode flips
```

`--bridge` writes the multi-slice bridge link with `--bridge-theta` (default 0.9π; π/2 until 2026-12-07) on
`--bridge-slice` (default `all`). In the singlet-fission validation (8-site polyenes and a π-dimer, βκ = 8 and 24)
0.9π gave the four-field correlators lighter tails and 0.5–0.8× the errors of π/2 at the same cost.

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
  as at `mu = 0`, and the results are biased: use the multi-slice bridge (and mode flips).
* **Multi-fermion correlators** (`python/ppp_wickn.py`, `python/ppp_reduce_wick.py`): correlator matrices
  `<O_i(s+τ) O_j^+(s)>` of operators with any number of fermion fields on a window of hopping eigenvectors:
  one-body, excitons and pairs of definite spin, trions (`S = 1/2, 3/2`), triplet pairs (`¹TT`, `³TT`, `⁵TT`),
  charged sectors, and their charge-conjugation images. Per configuration each term is a product of two
  determinants (one per spin) of window-projected propagators, so no full propagator is stored:
  1. measure `type: eigenbasis` with `fermiWindow` or `eigenvalueIndices` (`Executables/Hubbard/propagator`,
     also on the stored fields of an existing ensemble);
  2. build an operator set: `python ppp_opset.py run.yml -o ops.h5 --families exciton tt` (symmetry channels;
     families exciton, tt, particle (empty orbitals), hole (occupied orbitals), trion+ (X+), trion-;
     `--symmetry tube_symmetry.h5` for tubes and tori:
     channels of definite momentum of the translations, C2' at k = -k), or with the builders of `ppp_wickn` and
     `ppp_wickn.save_operator_set`;
  3. `python ppp_reduce_wick.py run.yml --ops ops.h5 --stage1 reduced/run.h5 --bin B` (stage-1 file for the
     bridge-link and phase weights; `--weights w.npz` with arrays `ids`, `weight` instead). A bridge-link run at
     real action needs neither: the eigenbasis measurement also writes the site-basis diagonal
     `diag(invM[t,t])` (Nt, Nx), and 1/Λ comes from it for any window (`weights_from = measured`); a complete
     window measured before that dataset existed uses its equal-time blocks (`window`). For a partial window
     measured earlier, rerun `propagator` on the stored fields: it adds only `diag(invM[t,t])`;
  4. `ppp_analysis.WickChain` and `wick_bins` give reweighted pseudo-bins for the GEVP;
     `python ppp_wick_spectrum.py run.yml --ops ops.h5 --wick wick/run_c*.h5` gives the GEVP energies of every
     sector, and `ppp_edcheck.py` the same against exact diagonalization (≤ 8 sites, or `--ed-wick` with a
     `ppp_ed_wick.py` file, up to about 14 sites). Sectors with complex operators or orbitals (definite momentum) use
     the Hermitian part of the correlators and a Hermitian GEVP.

  Both check heavy tails (`ppp_analysis.wick_tail_profile`): the Hill exponent α of the diagonal correlators per
  configuration, and `tau_tail`, up to which α ≥ 2. Beyond it the variance is infinite and bin errors are unreliable
  (four-field correlators: z² up to 2.5–3 against exact), so fit windows reaching past it are marked
  (`--tails warn`) or ended there (`--tails clip`).

  **Source operators that see the field.** With `measurements: dressedSources: true` the eigenbasis measurement also
  writes, for the particles, the propagators whose source vectors are multiplied site by site by
  `d_s(x) = φ(s,x) - mean_x φ(s,x)`, the field of their own time slice s (`dressed/invM[t,<s>]`, `dressed/invM[<s>,t]`,
  `dressed/d[<s>]`). `ppp_reduce_wick.py --dressed` turns them into `K`, the derivative of the correlator with respect
  to the strength a of the dressing

  ```text
  electron:  c^+_b -> sum_x v_b(x) (1 + i a d_s(x)/δ) c^+_x        hole:  c_a -> sum_x v_a(x)^* (1 - i a d_s(x)/δ) c_x
  ```

  (first order in a, sink operators unchanged), so that `<O_i(τ) O_j^+(0; a)> = C + a K` for any a. `-iφ/δ` stands for
  the electrostatic potential, so the carriers of the source operator react to the potential at their own site. The
  energies are the same as with plain sources; the contamination by excited states is smaller for a good choice of a
  (about 0.11/κ on 10- and 12-site tori). `ppp_analysis.wick_bins(..., real=False, dressing=a)` gives the bins of
  `C + a K`; the matrix is not Hermitian. An ensemble measured before gets the dressed propagators from another run of
  `propagator` on the same file; the existing components are kept.

  **Every time slice as a source.** With `measurements: allTimeSources: true` the eigenbasis measurement also writes, for
  the particles, the propagators from every time slice s to the sinks at most `maxTau` later and earlier
  (`allTimeSources/invM[s+T,s]`, `allTimeSources/invM[s,s+T]`, entry (s, T, i, j); with `dressedSources` also their dressed
  versions). They come from the stable equal-time propagators of all slices, multiplied by the factors of the fermion
  matrix, so all Nt sources cost one pass of the measurement, where `Number Time Sources: n` takes a pass with a full column
  and row per source and species. Rounding errors grow like `e^{Wτ}` (W: largest |eigenvalue| of the hopping matrix), hence
  `maxTau`: by default 24/W, i.e. 8/κ on honeycomb lattices, where they are about 1e-7 (checked in every configuration and
  logged), and at most β/2, which covers every τ. `ppp_reduce_wick.py --all-time-sources` averages over all Nt sources for
  `τ ≤ maxTau` and `τ ≥ β - maxTau`, and takes the τ in between from the other time sources if all configurations have them.
  With `Number Time Sources: 0` nothing else is measured (particles only: `invM[t,t]`, `diag(invM[t,t])`, `Q` and
  `allTimeSources`), at a small fraction of the cost, and the τ in between are nan in the reduced file: keep them out of the
  fits. Both options can be added to an ensemble measured before; the existing components are kept.

  Values are full correlators, operator-ordered at `τ = 0`, with the antiperiodic sign applied to odd operators whose
  sink wraps around `β`. Unlike stage 2 there is no restriction to `mu = 0`; only the charge-conjugation map needs a
  bipartite lattice at `mu = 0`. `python/test_ppp_wickn.py` checks every formula against exact Fock-space traces
  (1 to 5 fields, wrapped sinks, complex windows and fields, dressed sources, every time slice as a source), the
  spin-tensor property of the builders, agreement with `ppp_wick`, and charge conjugation.

The meta data of an ensemble contains the interaction (`<name>/Meta/PPP/{form,V,...}`).

Slides explaining these changes, the spin-basis restriction, the ED benchmarks, exact Fourier
acceleration and the bugs fixed along the way are research notes, kept in a separate repository
(`NSL-notes`), not in NSL.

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

`python/ppp_ed_wick.py` is the same benchmark for the multi-fermion correlators of `ppp_reduce_wick.py`: for an
operator set (`ppp_wickn.save_operator_set`) it computes the exact `C_ij(τ)` and one-point functions of every sector
at the same `Nt` (sparse one-spin operators, up to about 14 sites), and with `--spectrum n` the `n` lowest levels of
the transfer matrix and of `H` in the sector of the ground state and in every sector the operator sets reach from it
(N ± 1 for carriers and trions, S_z ≠ 0; energies from the ground state), with `S(S+1)`, the eigenvalues of the translations
and the C2' parity of a `ppp_tube.py` symmetry file (`--symmetry`), and the overlaps `<n|O_j^+|0>`, `<0|O_i|n>`:

```sh
python python/ppp_ed_wick.py --self-test            # every operator kind against brute-force Fock-space traces
python python/ppp_ed_wick.py run.yml --ops ops.h5 -o run_edw.h5 --symmetry tube_symmetry.h5 --spectrum 60
```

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

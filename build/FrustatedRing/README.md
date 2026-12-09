# build/FrustatedRing

Data generation for the frustrated Ising ring (J, JL, JR = 1, 0.5, 0.45).
Scripts are grouped in one folder per pipeline, with the same names as in
`executables/FrustatedRing/`. Run each script from its own folder; it writes
to `../../../generated/FrustatedRing/`, in one subfolder per file prefix
(`ParametersLZR/`, `QuantumResourcesvsT/`, `QuantumResourcesSeedScan/`,
`FidelityRobustnessvsT/`, `WhiteNoisevsT/`), created if missing.

| Folder | Contents |
|---|---|
| `QuantumResourcesvsT/` | `run_LZR*.py`, `run_linear*.py`, `merge_LZR.py`, `merge_linear*.py`, `generate_more_spectrum.py` |
| `QuantumResourcesSeedScan/` | `run_LZR_seed_scan_FF_bounded.py`, `merge_LZR_seed_scan.py` |
| `FidelityRobustnessvsT/` | `run_fidelity_robustness.py`, `merge_fidelity_robustness.py` |
| `WhiteNoisevsT/` | `run_white_noise.py`, `merge_white_noise.py` |
| `LandscapesLZR/` | `parameter_generation_LZR.py` (writes `ParametersLZR/`) |
| `obsolete/` | the three obsolete tests below |

## Pipeline

1. `run_*.py T N`: one job per T (cluster array), writes
   `QuantumResourcesvsT_N={N}_T={T}_{LZR{tag} | linear}.npz`.
2. `merge_*.py`: joins the per-T files into one `..._N={N}_...npz` (keys
   prefixed `T={T}_`). Range from the env vars `T_MIN`, `T_MAX`, `STEP`.
   `merge_LZR.py`, `merge_linear.py`, `merge_fidelity_robustness.py` and
   `merge_white_noise.py` with env `APPEND=1` add the new T to the existing
   merged file instead (to extend the T range of an earlier run); they stop
   if the merged file is missing or already has any of the new T
   (`src/merge_utils.py`).
3. Optional post-processing of the merged file: `generate_more_spectrum.py`,
   `run_fidelity_robustness.py`.
4. `graphs/FrustatedRing/TStarvsN.py` stores the broken-line fit of the
   final energy error and T* in the merged LZR file (keys `fit_*`,
   `src/tstar_fit.py`). `APPEND=1` and `generate_more_spectrum.py` drop it,
   since it would be stale: run `TStarvsN.py` again afterwards.

Common to every LZR run: LZS ansatz with M = 2 plateaus (7 parameters), best
of several random initial points (`src/parallel.py`), then one evolution of
the best schedule saving schedule, energy, e0/e1/gap, p0/p1, and magic and
entanglement every 10 steps.

## LZR, spin basis (Z2 +1 sector, `SparseGRAPEModel`)

| Script | tag | Optimizer | Bounds | Steps / unit T | Initial points |
|---|---|---|---|---|---|
| `run_LZR.py` | (none) | GRAPE | no | 10 | best of 50 |
| `run_LZR_bounded.py` | `_bounded` | GRAPE | yes | 100 | best of 50 |
| `run_LZR_bounded_more_T.py` | `_bounded_more_T` | GRAPE | yes | 10 (cheaper, for a larger T range) | best of 50 |
| `run_LZR_SA.py` | `_SA` | simulated annealing | no | 50 | best of 5 |
| `run_LZR_bounded_SA.py` | `_bounded_SA` | simulated annealing | yes | 50 | best of 5 |
| `run_LZR_NoGrad.py` | `_NoGrad` | COBYLA, gradient-free (`SchedulerTrainer`) | no | 100 | seed 6 only |
| `run_LZR_no_random.py` | `_no_random` | GRAPE | no | 100 | deterministic (`random=False`) |

Obsolete tests (in `obsolete/`):

- `run_LZR_step_test.py`: `run_LZR_no_random.py` from the random initial
  point of seed 6.
- `run_LZR_bounded_magic_test.py`: `run_LZR_bounded_more_T.py` with the magic
  of the lifted 2^N state instead of the sector state.
- `run_LZR_bounded_SA_test.py`: T = 80 and N = 7 hard-coded, one SA run
  (seed 0), no parallelism. Despite the name, `bounds_opt` is not set.

## LZR, free fermions (`NambuGRAPEModel`, O(N^3) per step)

All of them: GRAPE, 100 steps per unit T, magic by Majorana sampling
(1000 samples).

| Script | Arguments | tag | What differs |
|---|---|---|---|
| `run_LZR_FF.py` | `T N` | `_FF` | unbounded, best of 200 |
| `run_LZR_FF_bounded.py` | `T N` | `_FF_bounded` | bounded, best of 200 (keep in sync with `run_LZR_FF.py`) |
| `run_LZR_FF_bounded_ws.py` | `T0 N T_MIN T_MAX STEP` | `_FF_bounded_ws_T0={T0}` | best of 200 at T0 only; every other T starts from its neighbour's optimum (warm start). One job does the whole T range |
| `run_LZR_FF_bounded_ws_fixed_seed.py` | `T0 N T_MIN T_MAX STEP SEED` | `_FF_bounded_ws_fixed_seed_T0={T0}_seed={SEED}` | same, but T0 is a single run from SEED |
| `run_LZR_seed_scan_FF_bounded.py` | `T N SEED` | `_FF_bounded` | fixed T, one run per seed (0..199 = the initial points of `run_LZR_FF_bounded.py`). Writes `QuantumResourcesSeedScan_..._seed={SEED}_...`; seed 0 also stores s* and the minimum gap |

## Linear schedule (free fermions)

- `run_linear.py T N`: s = t/T, 100 steps per unit T. Also the magic of the
  instantaneous ground state. Reference for the LZR plots.
- `run_linear_more_T.py`: identical, only the output name changes
  (`_linear_more_T`), to run a larger T range separately.

## Merge

| Script | Arguments | Joins |
|---|---|---|
| `merge_LZR.py` | `N TAG` | `run_LZR*` outputs (default T = 1..200; `APPEND=1` adds to the existing merged file) |
| `merge_linear.py` / `merge_linear_more_T.py` | `N` | `run_linear*` outputs (default T = 5..400, step 5; `APPEND=1` only in `merge_linear.py`) |
| `merge_LZR_seed_scan.py` | `N T TAG` | seed scan (env `SEED_MIN`, `SEED_MAX`, default 0..199) |
| `merge_fidelity_robustness.py` | `N [TAG]` | `run_fidelity_robustness.py` outputs (`APPEND=1` adds to the existing merged file) |
| `merge_white_noise.py` | `N [TAG]` | `run_white_noise.py` outputs, compressed (`APPEND=1` adds to the existing merged file) |

## Other

- `parameter_generation_LZR.py T N`: free fermions (`NambuGRAPEModel`),
  bounded GRAPE from seeds 0..9 (one process per seed), saves all 10 optima
  to `ParametersLZR_T={T}_N={N}.npz`. Input of the
  `graphs/FrustatedRing/LZR*ThetaLandscape*.py` (plane in the raw parameters
  theta) and `LZR*ScheduleLandscape*.py` (plane in the schedule variables
  tau_k/T, s_m) scripts.
- `run_fidelity_robustness.py T N [TAG] [EXACT]`: reads the merged
  `QuantumResourcesvsT_N={N}_LZR{TAG}.npz`. Full 2^N space: robustness
  matrices (second order) and exact fidelity under global fields, for the
  LZR schedule and the linear one at the same T. `EXACT=0` skips the exact
  fidelities (most of the cost): the output then has no `lambdas` or
  `fidelity_*` keys (`exact_fidelities` says which case it is).
- `run_white_noise.py T N [TAG]`: reads the merged
  `QuantumResourcesvsT_N={N}_LZR{TAG}.npz`. Full 2^N space: final-state
  populations under global additive white noise xi(t) sum_i sigma^a_i,
  <xi(t) xi(t')> = Gamma delta(t - t') (Gamma in units of J), by stochastic
  trajectories (`src/white_noise.py`), for the LZR schedule and the linear
  one at the same T, axes x and z, on a logarithmic grid of Gamma. Saves the
  per-trajectory populations (ground space, its Pi = +1 part, noiseless final
  state, Pi = +1 sector), their mean and standard error, the seed, and the
  minimum of the stored gap (`gap_min`, even sector) to rescale Gamma
  afterwards. Writes `WhiteNoisevsT_N={N}_T={T}_LZR{TAG}.npz`; one process
  per (schedule, axis, Gamma). Per-trajectory values in float32 and
  `np.savez_compressed`; `pi_plus` only for axis z (1 by symmetry for x); no
  schedules (the LZR one is in the merged QuantumResourcesvsT file, the
  linear one is t/T on `make_time_grids(T, nsteps)`), but `theta` of the LZR
  schedule to identify it. Validation: `tests/test_white_noise.py`.
- `generate_more_spectrum.py N TAG NLEVELS`: recomputes the spectrum of a
  merged LZR file with NLEVELS levels and **overwrites it in place** (also
  moves old files to the midpoint grid).

"""
Validation of src/white_noise.py (trajectories under global white noise).

    python tests/test_white_noise.py        # from the repo root; prints a report
    pytest tests/test_white_noise.py        # the same checks, if pytest is there

Checks (fixed seeds, so the numbers are reproducible):
  a) Gamma = 0 reproduces the noiseless populations of FidelityRobustness
     (same schedule, same grid).
  b) N = 3 and N = 5, axes x and z: the mean over trajectories agrees with the
     Lindblad equation integrated on the same midpoint grid within a few
     standard errors; the systematic difference (exact mean of the discrete
     scheme, Gauss-Hermite, minus Lindblad) shrinks when dt is refined.
  c) Convergence in dt at fixed Gamma, nsteps x1, x2, x4, with the LZR
     schedule re-evaluated analytically from theta on every grid.
  d) Noise along x keeps the population of Pi = +1 at 1 (machine precision);
     noise along z does not.

N = 5 uses the LZR schedule of the merged
QuantumResourcesvsT_N=5_LZR_FF_bounded.npz (theta, bounded LZS ansatz);
there is no merged file for N = 3, which uses the linear schedule.
"""

import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from src.annealing_utils import get_driver_hamiltonian, get_longitudinal_hamiltonian
from src.fidelity_robustness import REFERENCES, FidelityRobustness
from src.hamiltonian_utils import frustrated_ring_jij_hz
from src.sparse_grape_method import SparseGRAPEModel
from src.time_grid import make_time_grids
from src.white_noise import (
    OBSERVABLES,
    WhiteNoiseTrajectories,
    density_observables,
    lindblad_final_density,
    mean_and_sem,
    scheme_mean_density,
    standard_normals,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MERGED = os.path.join(
    REPO,
    "generated",
    "FrustatedRing",
    "QuantumResourcesvsT",
    "QuantumResourcesvsT_N={N}_LZR_FF_bounded.npz",
)
J, JL, JR = 1.0, 0.5, 0.45
STEPS_PER_UNIT_T = 100  # as the build scripts
SEED = 20261209
N_SIGMA = 4.0  # pass threshold of the statistical comparisons (report: ~3)


# ── problem set-up ────────────────────────────────────────────────────────────
def hamiltonians(nqubits):
    jij, hz = frustrated_ring_jij_hz(nqubits, J, JL, JR)
    dim = 2**nqubits
    return (
        get_driver_hamiltonian(nqubits=nqubits),
        get_longitudinal_hamiltonian(jij, hz),
        np.ones(dim, dtype=complex) / np.sqrt(dim),
    )


def lzs_schedule_ctrl(theta, tf, nsteps, bounds_opt=True):
    """The LZS ansatz of theta evaluated analytically on the control grid of
    `nsteps` steps (schedule machinery only, as schedules_from_saved)."""
    one = sp.identity(1, format="csr")
    ansatz = SparseGRAPEModel(
        initial_state=np.ones(1),
        target_hamiltonian=one,
        initial_hamiltonian=one,
        reference_hamiltonian=one,
        tf=tf,
        number_of_parameters=(len(theta) - 1) // 3,
        nsteps=nsteps,
        type="LZS",
        bounds_opt=bounds_opt,
    )
    return ansatz.get_driving(np.asarray(theta).ravel(), grid="control")[1]


def schedule_ctrl(nqubits, tf, refine=1):
    """(schedule_ctrl, name) on the grid of refine * 100 steps per unit T: LZR
    from theta when the merged file exists, linear otherwise."""
    nsteps = int(round(refine * STEPS_PER_UNIT_T * tf))
    path = MERGED.format(N=nqubits)
    if os.path.exists(path):
        data = np.load(path)
        prefix = f"T={tf}_"
        theta = data[prefix + "theta"].ravel()
        schedule = lzs_schedule_ctrl(theta, float(tf), nsteps)
        if refine == 1:
            # the analytic re-evaluation must reproduce what was propagated
            saved = data[prefix + "schedule_ctrl"]
            assert np.array_equal(schedule, saved), "theta does not reproduce schedule_ctrl"
        return schedule, "LZR_FF_bounded"
    _, times_ctrl, _ = make_time_grids(tf, nsteps)
    return times_ctrl / tf, "linear"


def trajectories(nqubits, tf, axis, refine=1, batch_size=None):
    h_driver, h_target, psi0 = hamiltonians(nqubits)
    sched, name = schedule_ctrl(nqubits, tf, refine)
    traj = WhiteNoiseTrajectories(
        nqubits, h_driver, h_target, psi0, sched, tf, axis=axis, batch_size=batch_size
    )
    return traj, name


def density_references(traj, gamma, n_quadrature=40):
    """(Lindblad, exact scheme mean) observables on the grid of traj."""
    rob = traj.robustness
    args = (
        rob.driver_hamiltonian,
        rob.target_hamiltonian,
        traj.noise_operator,
        traj.initial_state,
        traj.schedule_ctrl,
        traj.tf,
        gamma,
    )
    rho_lindblad = lindblad_final_density(*args)
    rho_scheme = scheme_mean_density(*args, n_quadrature=n_quadrature)
    return density_observables(rho_lindblad, traj), density_observables(rho_scheme, traj)


# ── a) Gamma = 0 ──────────────────────────────────────────────────────────────
def check_gamma_zero(nqubits=5, tf=5):
    report = {}
    for axis in ("x", "z"):
        traj, name = trajectories(nqubits, tf, axis, batch_size=8)
        h_driver, h_target, psi0 = hamiltonians(nqubits)
        # independent object with the default (local) operators
        reference = FidelityRobustness(
            nqubits, h_driver, h_target, psi0, traj.schedule_ctrl, tf
        )
        psi = reference.final_states(np.zeros(3 * nqubits))
        expected = {ref: reference.population(psi, ref) for ref in REFERENCES}
        sampled = traj.sample([0.0], n_trajectories=16, seed=SEED)
        diff = max(np.abs(sampled[ref] - expected[ref]).max() for ref in REFERENCES)
        report[axis] = (name, expected, diff)
        assert diff < 1e-12, f"Gamma = 0, axis {axis}: max difference {diff:.3g}"
    return report


def test_gamma_zero():
    check_gamma_zero()


# ── b) trajectories vs Lindblad ───────────────────────────────────────────────
CASES_B = [  # (N, T, Gamma, trajectories)
    (3, 5, 0.05, 4000),
    (5, 5, 0.02, 4000),
]


def check_against_lindblad(nqubits, tf, gamma, n_trajectories, axis):
    traj, name = trajectories(nqubits, tf, axis)
    start = time.perf_counter()
    sampled = traj.sample([gamma], n_trajectories, seed=SEED)
    elapsed = time.perf_counter() - start
    lindblad, scheme = density_references(traj, gamma)
    rows = {}
    for obs in OBSERVABLES:
        mean, sem = mean_and_sem(sampled[obs][0])
        rows[obs] = dict(
            mean=float(mean),
            sem=float(sem),
            lindblad=lindblad[obs],
            scheme=scheme[obs],
        )
        for target in ("lindblad", "scheme"):
            diff = mean - rows[obs][target]
            if sem > 1e-12:
                z = diff / sem
                assert abs(z) < N_SIGMA, (
                    f"N={nqubits} axis {axis} {obs}: {z:.2f} SE from {target}"
                )
            else:  # deterministic observable (pi_plus with noise along x)
                assert abs(diff) < 1e-10, f"N={nqubits} axis {axis} {obs}: {diff:.3g}"
    return name, rows, elapsed / n_trajectories


def systematic_vs_dt(nqubits, tf, gamma, axis, refines=(1, 2, 4)):
    """max over observables |scheme mean - Lindblad| on each grid, and the
    Lindblad observables on each grid (dt convergence of Lindblad itself)."""
    out = []
    for refine in refines:
        traj, _ = trajectories(nqubits, tf, axis, refine)
        lindblad, scheme = density_references(traj, gamma)
        bias = {obs: scheme[obs] - lindblad[obs] for obs in OBSERVABLES}
        out.append((refine, traj.dt, bias, lindblad))
    return out


def test_against_lindblad():
    for nqubits, tf, gamma, n_traj in CASES_B:
        for axis in ("x", "z"):
            check_against_lindblad(nqubits, tf, gamma, n_traj, axis)


def test_systematic_shrinks_with_dt():
    for nqubits, tf, gamma, _ in CASES_B:
        for axis in ("x", "z"):
            rows = systematic_vs_dt(nqubits, tf, gamma, axis)
            worst = [max(abs(v) for v in bias.values()) for _, _, bias, _ in rows]
            assert worst[1] < 0.7 * worst[0] and worst[2] < 0.7 * worst[1], worst


# ── c) convergence in dt (trajectories) ───────────────────────────────────────
def check_dt_convergence(nqubits=5, tf=5, gamma=0.02, n_trajectories=4000, axis="z"):
    rows = []
    finest = None
    for refine in (4, 2, 1):
        traj, name = trajectories(nqubits, tf, axis, refine)
        sampled = traj.sample([gamma], n_trajectories, seed=SEED)
        lindblad, scheme = density_references(traj, gamma)
        if finest is None:
            finest = lindblad
        stats = {obs: mean_and_sem(sampled[obs][0]) for obs in OBSERVABLES}
        rows.append((refine, traj.dt, name, stats, scheme, lindblad))
    return rows[::-1], finest


def test_dt_convergence():
    rows, finest = check_dt_convergence()
    for _, _, _, stats, _, _ in rows:
        for obs, (mean, sem) in stats.items():
            if sem > 1e-12:
                assert abs(mean - finest[obs]) < N_SIGMA * sem + 2e-3


# ── d) Pi = +1 sector ─────────────────────────────────────────────────────────
def check_parity(nqubits=5, tf=5, gamma=1.0, n_trajectories=64):
    out = {}
    for axis in ("x", "z"):
        traj, _ = trajectories(nqubits, tf, axis)
        eta = standard_normals(SEED, 0, n_trajectories, traj.nsteps)
        states = traj.final_states(traj.noise_amplitudes(gamma, eta))
        minus = np.sum(np.abs((states - states[:, ::-1]) / 2) ** 2, axis=1)
        out[axis] = (float(minus.max()), float(minus.mean()))
    assert out["x"][0] < 1e-20, out
    assert out["z"][1] > 1e-3, out
    return out


def test_parity():
    check_parity()


# ── report ────────────────────────────────────────────────────────────────────
def main():
    np.set_printoptions(precision=6)
    print("a) Gamma = 0 vs FidelityRobustness (N=5, T=5)")
    for axis, (name, expected, diff) in check_gamma_zero().items():
        pops = ", ".join(f"{k} {v:.6f}" for k, v in expected.items())
        print(f"   axis {axis} [{name}]: {pops}; max |diff| = {diff:.2e}")

    print("\nb) trajectories vs Lindblad (same grid) and vs the exact scheme mean")
    for nqubits, tf, gamma, n_traj in CASES_B:
        for axis in ("x", "z"):
            name, rows, per_traj = check_against_lindblad(
                nqubits, tf, gamma, n_traj, axis
            )
            print(
                f"   N={nqubits} T={tf} [{name}] axis {axis} Gamma={gamma} "
                f"L={n_traj} ({per_traj * 1e3:.2f} ms/trajectory)"
            )
            for obs, r in rows.items():
                if r["sem"] > 1e-12:
                    z_l = f"{(r['mean'] - r['lindblad']) / r['sem']:+.2f} SE"
                    z_s = f"{(r['mean'] - r['scheme']) / r['sem']:+.2f} SE"
                else:  # deterministic (pi_plus with noise along x)
                    z_l = f"diff {r['mean'] - r['lindblad']:+.1e}"
                    z_s = f"diff {r['mean'] - r['scheme']:+.1e}"
                print(
                    f"     {obs:17s} traj {r['mean']:.5f} +- {r['sem']:.5f} | "
                    f"Lindblad {r['lindblad']:.5f} ({z_l}) | "
                    f"scheme {r['scheme']:.5f} ({z_s})"
                )
        for axis in ("x", "z"):
            print(f"   systematic (scheme - Lindblad), N={nqubits} axis {axis}:")
            for refine, dt, bias, _ in systematic_vs_dt(nqubits, tf, gamma, axis):
                values = " ".join(f"{k} {v:+.2e}" for k, v in bias.items())
                print(f"     nsteps x{refine} (dt={dt:.4g}): {values}")

    print("\nc) dt convergence at fixed Gamma (N=5, T=5, Gamma=0.02, axis z)")
    rows, finest = check_dt_convergence()
    for refine, dt, name, stats, scheme, lindblad in rows:
        print(f"   nsteps x{refine} (dt={dt:.4g}) [{name}]")
        for obs, (mean, sem) in stats.items():
            print(
                f"     {obs:17s} traj {mean:.5f} +- {sem:.5f} | scheme "
                f"{scheme[obs]:.6f} | Lindblad {lindblad[obs]:.6f} | "
                f"traj - Lindblad(x4) = {mean - finest[obs]:+.5f}"
            )

    print("\nd) population outside Pi = +1, ||P_- psi||^2 (N=5, T=5, Gamma=1)")
    for axis, (worst, mean) in check_parity().items():
        print(f"   axis {axis}: max {worst:.2e}, mean {mean:.2e}")


if __name__ == "__main__":
    sys.exit(main())

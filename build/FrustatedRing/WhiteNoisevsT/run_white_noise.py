"""Fidelity under global white noise (trajectories, full 2^N) of a merged LZR file and the linear schedule. Arguments: T N [TAG]. See ../README.md."""

import os
import sys
import time

import numpy as np

from src.annealing_utils import (
    get_driver_hamiltonian,
    get_longitudinal_hamiltonian,
)
from src.hamiltonian_utils import frustrated_ring_jij_hz
from src.parallel import available_cpus, make_pool
from src.time_grid import schedules_from_saved
from src.white_noise import OBSERVABLES, WhiteNoiseTrajectories, mean_and_sem

T = int(sys.argv[1])

N = int(sys.argv[2])  # odd; full 2^N space, cost ~ 2^N per step and trajectory
# tag of the optimized schedules to read: "_FF_bounded", "_bounded", ...
tag = sys.argv[3] if len(sys.argv) > 3 else ""
J, JL, JR = 1.0, 0.5, 0.45

# H = (1 - s) H_D + s H_P + xi(t) sum_i sigma^a_i, <xi(t) xi(t')> = Gamma
# delta(t - t'), Gamma in units of J. One axis per simulation
axes = ("x", "z")
gammas = np.logspace(-6, 0, 19)  # 3 points per decade
n_trajectories = 1000  # per (schedule, axis, Gamma)
# eta of trajectory l: SeedSequence(seed, spawn_key=(l,)). The same eta for
# every Gamma, axis and schedule (common random numbers)
seed = 20261209

_trajectories = {}  # per worker process: one object per (schedule, axis)


def simulate(task):
    """Worker: per-trajectory observables {name: (n_trajectories,)} of one
    (schedule, axis, Gamma). The task carries the schedule, so the worker
    does not need the merged file."""
    schedule_name, schedule_ctrl, axis, gamma = task
    key = (schedule_name, axis)
    if key not in _trajectories:
        jij, hz = frustrated_ring_jij_hz(N, J, JL, JR)
        dim = 2**N
        _trajectories[key] = WhiteNoiseTrajectories(
            N,
            get_driver_hamiltonian(nqubits=N),
            get_longitudinal_hamiltonian(jij, hz),
            np.ones(dim, dtype=complex) / np.sqrt(dim),
            schedule_ctrl,
            T,
            axis=axis,
        )
    start = time.perf_counter()
    sampled = _trajectories[key].sample([gamma], n_trajectories, seed)
    elapsed = time.perf_counter() - start
    return {name: values[0] for name, values in sampled.items()}, elapsed


# the guard is needed by the worker processes ("spawn", src/parallel.py):
# they import this file again and must not repeat what follows
if __name__ == "__main__":
    start = time.perf_counter()

    # ── schedules ─────────────────────────────────────────────────────────────
    data = np.load(f"../../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N}_LZR{tag}.npz")
    prefix = f"T={T}_"
    # s(t) at the cell midpoints of the optimized schedule (old and new files)
    saved = schedules_from_saved(data, prefix=prefix)
    times_ctrl = saved["times_ctrl"]
    schedules = {
        "LZR": saved["schedule_ctrl"],
        # linear schedule s = t / T on the same control grid (same eta)
        "linear": times_ctrl / T,
    }

    # minimum of the instantaneous gap stored in the merged file, to express
    # Gamma in units of it afterwards. It is the gap of the Z2 +1 (even
    # parity) sector, sampled on the state grid of the LZR schedule
    if prefix + "gap" in data:
        gap = np.asarray(data[prefix + "gap"])
        i_min = int(np.argmin(gap))
        gap_min = float(gap[i_min])
        gap_min_time = float(np.asarray(data[prefix + "times"])[i_min])
        gap_min_s = float(np.asarray(data[prefix + "schedule"])[i_min])
    else:
        print(f"WARNING: no {prefix}gap in the merged file; gap_min = NaN")
        gap_min = gap_min_time = gap_min_s = np.nan

    # ── noiseless reference (Gamma = 0) ───────────────────────────────────────
    jij, hz = frustrated_ring_jij_hz(N, J, JL, JR)
    driver_hamiltonian = get_driver_hamiltonian(nqubits=N)
    target_hamiltonian = get_longitudinal_hamiltonian(jij, hz)
    dim = 2**N
    psi_init_full = np.ones(dim, dtype=complex) / np.sqrt(dim)
    noiseless = {
        name: WhiteNoiseTrajectories(
            N, driver_hamiltonian, target_hamiltonian, psi_init_full, sched, T
        ).noiseless_observables()
        for name, sched in schedules.items()
    }

    # ── trajectories: one task per (schedule, axis, Gamma) ────────────────────
    # largest Gamma first: they are the most expensive tasks (expm_multiply
    # needs more terms), so the last round of the pool is shorter. The
    # results are matched by the value of Gamma, the order does not matter
    tasks = [
        (name, sched, axis, gamma)
        for gamma in gammas[::-1]
        for name, sched in schedules.items()
        for axis in axes
    ]
    n_workers = min(available_cpus(), len(tasks))
    with make_pool(n_workers, blas_threads=1) as pool:
        results = list(pool.map(simulate, tasks))

    per_trajectory = {}  # (schedule, axis, observable) -> (n_gammas, L)
    cpu_time = 0.0
    for (name, _, axis, gamma), (values, elapsed) in zip(tasks, results):
        cpu_time += elapsed
        g = int(np.flatnonzero(gammas == gamma)[0])
        for obs, row in values.items():
            per_trajectory.setdefault(
                (name, axis, obs), np.zeros((len(gammas), n_trajectories))
            )[g] = row
    seconds_per_trajectory = cpu_time / (len(tasks) * n_trajectories)

    # ── output ────────────────────────────────────────────────────────────────
    # keys population_{observable}_{axis}[_mean | _sem], with the suffix
    # _linear for the linear schedule (as in FidelityRobustnessvsT)
    arrays = {}
    for (name, axis, obs), values in per_trajectory.items():
        if axis == "x" and obs == "pi_plus":
            # S^x commutes with Pi: 1 to machine precision, not saved
            continue
        suffix = "_linear" if name == "linear" else ""
        # mean and SE from the float64 values; the per-trajectory values are
        # stored as float32 (populations in [0, 1]: 7 digits are far below
        # the statistical error)
        mean, sem = mean_and_sem(values, axis=1)
        arrays[f"population_{obs}_{axis}{suffix}"] = values.astype(np.float32)  # (n_gammas, L)
        arrays[f"population_{obs}_{axis}_mean{suffix}"] = mean
        arrays[f"population_{obs}_{axis}_sem{suffix}"] = sem  # std / sqrt(L)
    for name, values in noiseless.items():
        suffix = "_linear" if name == "linear" else ""
        for obs, value in values.items():
            arrays[f"population_noiseless_{obs}{suffix}"] = np.array([value])

    for name in schedules:
        suffix = "_linear" if name == "linear" else ""
        print(f"{name}: noiseless ground-space population "
              f"{noiseless[name]['ground_space']:.6f}")
        for axis in axes:
            mean = arrays[f"population_ground_space_{axis}_mean{suffix}"]
            sem = arrays[f"population_ground_space_{axis}_sem{suffix}"]
            print(f"  axis {axis}: Gamma, ground-space population")
            for gamma, m, e in zip(gammas, mean, sem):
                print(f"    {gamma:9.3e}  {m:.5f} +- {e:.5f}")

    # formateo consistente de T para evitar problemas de precisión en el nombre
    T_str = str(T)

    nombre_archivo = (
        f"../../../generated/FrustatedRing/WhiteNoisevsT/WhiteNoisevsT_N={N}_T={T_str}_LZR{tag}.npz"
    )

    # the schedules are not saved: the LZR one is in the merged
    # QuantumResourcesvsT file (this script cannot run without it) and the
    # linear one is times_ctrl / T, times_ctrl = make_time_grids(T, nsteps)[1].
    # theta identifies the LZR schedule that was propagated, to detect a
    # merged file regenerated afterwards with a different optimum
    theta = np.asarray(data[prefix + "theta"]).ravel() if prefix + "theta" in data else np.array([np.nan])

    os.makedirs(os.path.dirname(nombre_archivo), exist_ok=True)
    np.savez_compressed(
        nombre_archivo,
        T=np.array([T]),  # guardamos T explícitamente también, por seguridad
        dt=np.array([saved["dt"]]),
        nsteps=np.array([saved["nsteps"]]),
        space=np.array(["full"]),
        theta=theta,  # LZR parameters (NaN if the merged file has none)
        axes=np.array(axes),
        gammas=gammas,  # units of J; xi_n = sqrt(Gamma / dt) eta_n
        n_trajectories=np.array([n_trajectories]),
        seed=np.array([seed]),
        # pi_plus only for axis z (population_pi_plus_x* are not saved)
        observables=np.array(OBSERVABLES),
        # minimum gap of the merged file (even sector, LZR state grid)
        gap_min=np.array([gap_min]),
        gap_min_time=np.array([gap_min_time]),
        gap_min_s=np.array([gap_min_s]),
        seconds_per_trajectory=np.array([seconds_per_trajectory]),
        **arrays,
    )

    elapsed = time.perf_counter() - start
    print(f"{seconds_per_trajectory * 1e3:.2f} ms per trajectory ({n_workers} workers)")
    print("Completed!! ")
    print(f"Guardado: {nombre_archivo}")
    print(f"Elapsed time: {elapsed:.2f} seconds")

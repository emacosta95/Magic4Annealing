"""
Landscapes of max_t p_1 and max_t (1 - p_0), p_n the population of the n-th
lowest level (even sector) of the instantaneous Hamiltonian, t = 0..T, on the
schedule plane (phi = (tau_k/T, s_m), see src/landscape_utils.py)
through 3 of the 10 optima of ParametersLZR_T={T}_N={N}.npz
(build/FrustatedRing/LandscapesLZR/parameter_generation_LZR.py).
Usage: T N COMBO, COMBO = index into combinations(range(10), 3).
Free fermions, both from the same evolution, parallel over the points of the
plane; one figure each.
"""

import os
import sys
from itertools import combinations

import numpy as np

from src.landscape_utils import (
    RingLandscape,
    bounds_region,
    build_plane_basis,
    plot_landscape,
    scan_plane,
    schedule_coordinate_labels,
    schedule_coordinates,
)
from src.parallel import available_cpus
from src.sparse_grape_method import lzs_bounds

T = int(sys.argv[1])

N = int(sys.argv[2])  # odd; free fermions, no 2^N limit
J, JL, JR = 1.0, 0.5, 0.45

# ── time evolution parameters ─────────────────────────────────────────────────
# propagation steps per unit of time, as in the optimization of the
# parameters (build/FrustatedRing/LandscapesLZR/parameter_generation_LZR.py)
steps_per_unit = 100

# ── optimization parameters ───────────────────────────────────────────────────
number_parameters = 2  # M=2 plateaus/arms -> n_params = 3*M+1 = 7, matching
# Werner et al.'s reduction from Cote et al.'s ~100-parameter
# variational schedule down to 7 parameters
resolution = 50
# processes the points of the plane are spread over (all the cores of the job)
n_workers = available_cpus()

# theta -> (max p_1, max (1 - p_0)), in free fermions (src/landscape_utils.py)
landscape = RingLandscape(
    N,
    T,
    steps_per_unit=steps_per_unit,
    number_parameters=number_parameters,
    J=J,
    JL=JL,
    JR=JR,
)


def max_populations(theta):
    # module level: the worker processes of the scan call it. They import
    # this file again (everything above), not what follows the guard
    return landscape.max_populations(theta)


if __name__ == "__main__":
    filename = f"../../generated/FrustatedRing/ParametersLZR/ParametersLZR_T={T}_N={N}.npz"
    data = np.load(filename)
    seed_combinations = np.array(list(combinations(range(10), 3)))
    chosen_seeds = seed_combinations[int(sys.argv[3])]

    theta1 = data["theta_list"][chosen_seeds[0]]
    theta2 = data["theta_list"][chosen_seeds[1]]
    theta3 = data["theta_list"][chosen_seeds[2]]
    # plane in the schedule variables phi = (tau_k/T, s_m): the same
    # schedules as the optima, without the direction of theta that only
    # scales the raw durations
    theta1 = schedule_coordinates(theta1, number_parameters)
    theta2 = schedule_coordinates(theta2, number_parameters)
    theta3 = schedule_coordinates(theta3, number_parameters)

    # P[..., 0] = max p_1, P[..., 1] = max (1 - p_0), from the same evolution
    A, B, P, coords = scan_plane(
        theta1,
        theta2,
        theta3,
        max_populations,
        resolution=resolution,
        n_workers=n_workers,
    )
    # part of the plane within the bounds of the optimization (bounds_opt)
    region = bounds_region(
        theta1, theta2, theta3, A, B, lzs_bounds(number_parameters)
    )

    energies = {
        "theta1": landscape.energy(theta1),
        "theta2": landscape.energy(theta2),
        "theta3": landscape.energy(theta3),
    }
    # panels right of the heatmap: s(t) of the 3 optima and the components
    # of the axes e1, e2 of the plane
    schedules = landscape.schedule_curves(
        {"theta1": theta1, "theta2": theta2, "theta3": theta3}
    )
    _, e1, e2, _ = build_plane_basis(theta1, theta2, theta3)
    basis = (e1, e2, schedule_coordinate_labels(number_parameters))

    # (folder, colorbar label, title) of each figure, in the order of P
    figures = [
        ("MaxP1", r"$\mathrm{max}_t\, p_1$", "Max first excited population"),
        ("MaxExcited", r"$\mathrm{max}_t\,(1 - p_0)$", "Max excited population"),
    ]
    for k, (folder, label, title) in enumerate(figures):
        path = f"../../images/FrustatedRing/LandscapesLZRSchedule/{folder}/T={T}_N={N}"
        if not os.path.exists(path):
            os.makedirs(path)

        plot_landscape(
            A,
            B,
            P[..., k],
            coords,
            energies,
            label=label,
            title=f"{title} landscape T={T} N={N}",
            save_path=f"{path}/{chosen_seeds[0]}_{chosen_seeds[1]}_{chosen_seeds[2]}.png",
            region=region,
            schedules=schedules,
            basis=basis,
        )

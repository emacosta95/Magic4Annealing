"""
LZR vs linear schedule as a function of T: minimum gap, max/integrated
entanglement and magic, final energy error (with the broken-line fit and T*
of TStarvsN.py, if stored in the LZR file); gifs over T of probabilities,
schedule, energies, entanglement and magic.
Input: merged QuantumResourcesvsT_N={N}_LZR{tag}.npz and _linear.npz
(build/FrustatedRing/QuantumResourcesvsT/run_LZR* or run_linear + merge_*). Set tag, tag_T, N at the top.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from src.tstar_fit import FIT_PREFIX, current_fit, plot_fit


def load_data(archivo_salida):
    """
    Lee el .npz combinado y devuelve un diccionario:
    { T (int): {nombre_variable: array, ...}, ... }
    """
    data = np.load(archivo_salida)

    patron = re.compile(r"^T=(\d+)_(.+)$")
    resultado = {}

    for clave in data.files:
        if clave.startswith(FIT_PREFIX):  # T* fit (TStarvsN.py), read apart
            continue
        match = patron.match(clave)
        if not match:
            print(
                f"Aviso: clave '{clave}' no coincide con el patrón esperado, se omite."
            )
            continue

        T = int(match.group(1))
        nombre_variable = match.group(2)

        if T not in resultado:
            resultado[T] = {}

        resultado[T][nombre_variable] = data[clave]

    return resultado



tag = "_FF_bounded_ws_T0=100"  # "_NoGrad", "_step_test", "_bounded", "_no_random" or ""
tag_T = ""  # "_more_T" or ""
N = 7
nlevels = 2
SAVE_LINEAR = True  # False: skip the linear gifs (they only depend on N and tag_T)

# one folder per run; the static plots and the Entanglement/Magic gifs compare
# linear vs LZR and go to the LZR folder
path = f"../../images/FrustatedRing/QuantumResourcesvsT/N={N}_LZR{tag}{tag_T}/"
path_linear = f"../../images/FrustatedRing/QuantumResourcesvsT/N={N}_linear{tag_T}/"
os.makedirs(path, exist_ok=True)
if SAVE_LINEAR:
    os.makedirs(path_linear, exist_ok=True)

data_linear = load_data(
    f"../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N}_linear" + tag_T + ".npz"
)
file_LZR = (
    f"../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N}_LZR"
    + tag
    + tag_T
    + ".npz"
)
data_LZR = load_data(file_LZR)
# broken-line fit of the final energy error and T*, if TStarvsN.py stored it
with np.load(file_LZR) as data:
    fit_LZR = current_fit(data)

Tlist_linear = sorted(data_linear.keys())
Tlist_LZR = sorted(data_LZR.keys())

min_gap_linear = []
max_entanglement_linear = []
max_magic_linear = []
max_entanglement_gs_level = []
max_magic_gs_level = []
entanglement_integral_linear = []
entanglement_integral_gs_level = []
magic_integral_linear = []
magic_integral_gs_level = []
for T in Tlist_linear:
    min_gap_linear.append(np.min(data_linear[T]["gap"]))
    max_entanglement_linear.append(np.max(data_linear[T]["entanglement"]))
    max_magic_linear.append(np.max(data_linear[T]["magic"]))
    max_entanglement_gs_level.append(np.max(data_linear[T]["entanglement_gs_level"]))
    max_magic_gs_level.append(np.max(data_linear[T]["magic_gs_level"]))
    entanglement_integral_linear.append(
        (1 / T)
        * np.trapezoid(data_linear[T]["entanglement"], x=data_linear[T]["time_sub"])
    )
    entanglement_integral_gs_level.append(
        (1 / T)
        * np.trapezoid(
            data_linear[T]["entanglement_gs_level"], x=data_linear[T]["time_sub"]
        )
    )
    magic_integral_linear.append(
        (1 / T) * np.trapezoid(data_linear[T]["magic"], x=data_linear[T]["time_sub"])
    )
    magic_integral_gs_level.append(
        (1 / T)
        * np.trapezoid(data_linear[T]["magic_gs_level"], x=data_linear[T]["time_sub"])
    )


min_gap_LZR = []
max_entanglement_LZR = []
max_magic_LZR = []
entanglement_integral_LZR = []
magic_integral_LZR = []
for T in Tlist_LZR:
    min_gap_LZR.append(np.min(data_LZR[T]["gap"]))
    max_entanglement_LZR.append(np.max(data_LZR[T]["entanglement"]))
    max_magic_LZR.append(np.max(data_LZR[T]["magic"]))
    entanglement_integral_LZR.append(
        (1 / T) * np.trapezoid(data_LZR[T]["entanglement"], x=data_LZR[T]["time_sub"])
    )
    magic_integral_LZR.append(
        (1 / T) * np.trapezoid(data_LZR[T]["magic"], x=data_LZR[T]["time_sub"])
    )


plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_linear,
    min_gap_linear,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule",
)
plt.plot(
    Tlist_LZR, min_gap_LZR, ".-", linewidth=1, markersize=4.5, label="LZR schedule"
)
plt.xlabel("T")
plt.ylabel("Minimum Gap")
plt.legend()
plt.grid()
plt.savefig(f"{path}MinGap.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_linear,
    max_entanglement_linear,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule",
)
plt.plot(
    Tlist_LZR,
    max_entanglement_LZR,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="LZR schedule",
)
plt.plot(
    Tlist_linear,
    max_entanglement_gs_level,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule (ground state level)",
)
plt.xlabel("T")
plt.ylabel("Maximum Entanglement")
plt.legend()
plt.grid()
plt.savefig(f"{path}MaxEntanglement.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_linear,
    max_magic_linear,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule",
)
plt.plot(
    Tlist_LZR, max_magic_LZR, ".-", linewidth=1, markersize=4.5, label="LZR schedule"
)
plt.plot(
    Tlist_linear,
    max_magic_gs_level,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule (ground state level)",
)
plt.xlabel("T")
plt.ylabel("Maximum Magic")
plt.legend()
plt.grid()
plt.savefig(f"{path}MaxMagic.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_linear,
    entanglement_integral_linear,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule",
)
plt.plot(
    Tlist_LZR,
    entanglement_integral_LZR,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="LZR schedule",
)
plt.plot(
    Tlist_linear,
    entanglement_integral_gs_level,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule (ground state level)",
)
plt.xlabel("T")
plt.ylabel("Entanglement Integral")
plt.legend()
plt.grid()
plt.savefig(f"{path}EntanglementIntegral.png", dpi=200, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_linear,
    magic_integral_linear,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule",
)
plt.plot(
    Tlist_LZR,
    magic_integral_LZR,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="LZR schedule",
)
plt.plot(
    Tlist_linear,
    magic_integral_gs_level,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="Linear schedule (ground state level)",
)
plt.xlabel("T")
plt.ylabel("Magic Integral")
plt.legend()
plt.grid()
plt.savefig(f"{path}MagicIntegral.png", dpi=200, bbox_inches="tight")
plt.show()

# gap E_1 - E_0 at s = 1 (classical H_P, independent of N): the ground state
# breaks the weakest bond J_R, the first excited one of the two J_L bonds
JL, JR = 0.5, 0.45  # as in the build scripts
final_gap = 2 * (JL - JR)
theoretical_energy = -N + 2.45
final_energies = [data_LZR[T]["evo_energy"][-1] for T in Tlist_LZR]
errors = [final_energies[i] - theoretical_energy for i in range(len(final_energies))]
plt.figure(figsize=(7, 5))
plt.plot(
    Tlist_LZR,
    errors,
    ".-",
    linewidth=1,
    markersize=4.5,
    label="LZR schedule",
)
plt.axhline(
    final_gap,
    color="gray",
    linestyle="--",
    linewidth=1,
    label=rf"Final gap $E_1 - E_0 = 2(J_L - J_R) = {final_gap:.2g}$",
)
if fit_LZR is not None:
    plot_fit(plt.gca(), fit_LZR)
# plt.xscale("log")
plt.yscale("log")
plt.xlabel("T")
plt.ylabel("Error in Energy at final time")
plt.legend()
plt.grid()
plt.savefig(f"{path}FinalEnergyError.png", dpi=200, bbox_inches="tight")
plt.show()

print(np.min(final_energies))
print(np.argmin(final_energies))

N_linear = len(Tlist_linear)
N_LZR = len(Tlist_LZR)

Tlist_linear_reduced = [Tlist_linear[i] for i in range(0, N_linear, 20)]
Tlist_LZR_reduced = [Tlist_LZR[i] for i in range(0, N_LZR, 20)]


sequence_linear = list(range(len(Tlist_linear_reduced)))
sequence_LZR = list(range(len(Tlist_LZR_reduced)))

fig_gif, ax_gif = plt.subplots(figsize=(7, 5))


def animate_probs_linear(i):
    ax_gif.clear()

    idx = sequence_linear[i]
    T = Tlist_linear_reduced[idx]

    times = data_linear[T]["times"] / T
    p0 = data_linear[T]["p0"]
    p1 = data_linear[T]["p1"]
    ax_gif.plot(times, p0, ".-", linewidth=1, markersize=4.5, label="p0")
    ax_gif.plot(times, p1, ".-", linewidth=1, markersize=4.5, label="p1")

    ax_gif.set_title(f"Probabilities (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Probabilities")
    ax_gif.legend()
    ax_gif.grid()


if SAVE_LINEAR:
    ani = animation.FuncAnimation(
        fig_gif, animate_probs_linear, frames=len(sequence_linear), interval=1200
    )
    ani.save(f"{path_linear}Probabilities.gif", writer="pillow", fps=0.3)


def animate_probs_LZR(i):
    ax_gif.clear()

    idx = sequence_LZR[i]
    T = Tlist_LZR_reduced[idx]

    times = data_LZR[T]["times"] / T
    for j in range(nlevels):
        ax_gif.plot(
            times,
            data_LZR[T][f"p{j}"],
            ".-",
            linewidth=1,
            markersize=4.5,
            label=f"p{j}",
        )

    ax_gif.set_title(f"Probabilities (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Probabilities")
    ax_gif.legend()
    ax_gif.grid()


ani = animation.FuncAnimation(
    fig_gif, animate_probs_LZR, frames=len(sequence_LZR), interval=1200
)
ani.save(f"{path}Probabilities.gif", writer="pillow", fps=0.3)


def animate_schedule_linear(i):
    ax_gif.clear()

    idx = sequence_linear[i]
    T = Tlist_linear_reduced[idx]

    times = data_linear[T]["times"] / T
    schedule = data_linear[T]["schedule"]
    ax_gif.plot(times, schedule, ".-", linewidth=1, markersize=4.5, label="Schedule")
    ax_gif.plot(
        times, 1 - schedule, ".-", linewidth=1, markersize=4.5, label="1 - Schedule"
    )

    ax_gif.set_title(f"Schedule (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Schedule")
    ax_gif.legend()
    ax_gif.grid()


if SAVE_LINEAR:
    ani = animation.FuncAnimation(
        fig_gif, animate_schedule_linear, frames=len(sequence_linear), interval=1200
    )
    ani.save(f"{path_linear}Schedule.gif", writer="pillow", fps=0.3)


def animate_schedule_LZR(i):
    ax_gif.clear()

    idx = sequence_LZR[i]
    T = Tlist_LZR_reduced[idx]

    times = data_LZR[T]["times"] / T
    schedule = data_LZR[T]["schedule"]
    ax_gif.plot(times, schedule, ".-", linewidth=1, markersize=4.5, label="Schedule")
    ax_gif.plot(
        times, 1 - schedule, ".-", linewidth=1, markersize=4.5, label="1 - Schedule"
    )

    ax_gif.set_title(f"Schedule (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Schedule")
    ax_gif.legend()
    ax_gif.grid()


ani = animation.FuncAnimation(
    fig_gif, animate_schedule_LZR, frames=len(sequence_LZR), interval=1200
)
ani.save(f"{path}Schedule.gif", writer="pillow", fps=0.3)


def animate_energies_linear(i):
    ax_gif.clear()

    idx = sequence_linear[i]
    T = Tlist_linear_reduced[idx]

    times = data_linear[T]["times"] / T
    evo_energy = data_linear[T]["evo_energy"]
    e0 = data_linear[T]["e0"]
    e1 = data_linear[T]["e1"]

    ax_gif.plot(times, e0, "-", linewidth=1.5, markersize=4.5, label="E0")
    ax_gif.plot(times, e1, "-", linewidth=1.5, markersize=4.5, label="E1")
    ax_gif.plot(
        times,
        evo_energy,
        "--",
        linewidth=1.5,
        markersize=4.5,
        label="Evolution Energy",
        color="black",
    )
    ax_gif.set_title(f"Energy (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Energy")
    ax_gif.legend()
    ax_gif.grid()


if SAVE_LINEAR:
    ani = animation.FuncAnimation(
        fig_gif, animate_energies_linear, frames=len(sequence_linear), interval=1200
    )
    ani.save(f"{path_linear}Energies.gif", writer="pillow", fps=0.3)


def animate_energies_LZR(i):
    ax_gif.clear()

    idx = sequence_LZR[i]
    T = Tlist_LZR_reduced[idx]

    times = data_LZR[T]["times"] / T
    evo_energy = data_LZR[T]["evo_energy"]
    for j in range(nlevels):
        ax_gif.plot(
            times,
            data_LZR[T][f"e{j}"],
            "-",
            linewidth=1.5,
            markersize=4.5,
            label=f"E{j}",
        )

    ax_gif.plot(
        times,
        evo_energy,
        "--",
        linewidth=1.5,
        markersize=4.5,
        label="Evolution Energy",
        color="black",
    )
    ax_gif.set_title(f"Energy (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Energy")
    ax_gif.legend()
    ax_gif.grid()


ani = animation.FuncAnimation(
    fig_gif, animate_energies_LZR, frames=len(sequence_LZR), interval=1200
)
ani.save(f"{path}Energies.gif", writer="pillow", fps=0.3)


def animate_entanglement(i):
    ax_gif.clear()

    idx = sequence_LZR[i]
    T = Tlist_LZR_reduced[idx]

    times_linear = data_linear[T]["time_sub"] / T
    times_LZR = data_LZR[T]["time_sub"] / T
    magic_linear = data_linear[T]["entanglement"]
    magic_linear_gs = data_linear[T]["entanglement_gs_level"]
    magic_LZR = data_LZR[T]["entanglement"]

    ax_gif.plot(
        times_linear, magic_linear, "-", linewidth=1.5, markersize=4.5, label="Linear"
    )
    ax_gif.plot(
        times_linear,
        magic_linear_gs,
        "-",
        linewidth=1.5,
        markersize=4.5,
        label="Linear (ground state level)",
    )
    ax_gif.plot(times_LZR, magic_LZR, "-", linewidth=1.5, markersize=4.5, label="LZR")
    ax_gif.set_title(f"Entanglement (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Entanglement")
    ax_gif.legend()
    ax_gif.grid()


ani = animation.FuncAnimation(
    fig_gif, animate_entanglement, frames=len(sequence_LZR), interval=1200
)
ani.save(f"{path}Entanglement.gif", writer="pillow", fps=0.3)


def animate_magic(i):
    ax_gif.clear()

    idx = sequence_LZR[i]
    T = Tlist_LZR_reduced[idx]

    times_linear = data_linear[T]["time_sub"] / T
    magic_linear = data_linear[T]["magic"]
    magic_linear_gs = data_linear[T]["magic_gs_level"]
    times_LZR = data_LZR[T]["time_sub"] / T
    magic_LZR = data_LZR[T]["magic"]

    ax_gif.plot(
        times_linear, magic_linear, "-", linewidth=1.5, markersize=4.5, label="Linear"
    )
    ax_gif.plot(
        times_linear,
        magic_linear_gs,
        "-",
        linewidth=1.5,
        markersize=4.5,
        label="Linear (ground state level)",
    )
    ax_gif.plot(times_LZR, magic_LZR, "-", linewidth=1.5, markersize=4.5, label="LZR")
    ax_gif.set_title(f"Magic (T = {T})")
    ax_gif.set_xlim(0, 1)
    ax_gif.set_xlabel(r"$t/T$")
    ax_gif.set_ylabel("Magic")
    ax_gif.legend()
    ax_gif.grid()


ani = animation.FuncAnimation(
    fig_gif, animate_magic, frames=len(sequence_LZR), interval=1200
)
ani.save(f"{path}Magic.gif", writer="pillow", fps=0.3)

"""
Side-by-side comparison of two LZR files (tag/T vs tag2/T2), each with its
linear reference. Plots chosen with graph_type..graph_type4 (max_entang,
max_magic, final_energy, schedules, spectrum, magic_evo, ...). final_energy
also draws the broken-line fit and T* of TStarvsN.py, if stored in the file.
Input: merged QuantumResourcesvsT files (build/FrustatedRing/QuantumResourcesvsT/merge_LZR.py, merge_linear.py).
"""

import re

import matplotlib.pyplot as plt
import numpy as np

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

        Ti = int(match.group(1))
        nombre_variable = match.group(2)

        if Ti not in resultado:
            resultado[Ti] = {}

        resultado[Ti][nombre_variable] = data[clave]

    return resultado


graph_type = "max_entang"  # "max_entang", "max_magic", "final_energy", "entang_int", "magic_int", "min_gap", "probs", "schedules", "spectrum", "entang_evo", "magic_evo"
graph_type2 = "max_magic"  # "max_entang", "max_magic", "final_energy", "entang_int", "magic_int", "min_gap", "probs", "schedules", "spectrum", "entang_evo", "magic_evo"
graph_type3 = "final_energy"  # "max_entang", "max_magic", "final_energy", "entang_int", "magic_int", "min_gap", "probs", "schedules", "spectrum", "entang_evo", "magic_evo"
graph_type4 = "schedules"

nlevels = 2  # number of energy levels to plot in the spectrum

T = 100
T2 = 140

tag = "_FF_bounded_ws_T0=100"  # "_NoGrad", "_step_test", "_bounded", "_no_random" or ""
tag_T = ""  # "_more_T" or ""
N = 7

tag2 = "_FF_bounded_ws_T0=100"  # "_NoGrad", "_step_test", "_bounded", "_no_random" or ""
tag_T2 = ""
N2 = N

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
data_linear2 = load_data(
    f"../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N2}_linear" + tag_T2 + ".npz"
)
file_LZR2 = (
    f"../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N2}_LZR"
    + tag2
    + tag_T2
    + ".npz"
)
data_LZR2 = load_data(file_LZR2)
# broken-line fits of the final energy error and T*, if TStarvsN.py stored them
with np.load(file_LZR) as data:
    fit_LZR = current_fit(data)
with np.load(file_LZR2) as data:
    fit_LZR2 = current_fit(data)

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
for Ti in Tlist_linear:
    min_gap_linear.append(np.min(data_linear[Ti]["gap"]))
    max_entanglement_linear.append(np.max(data_linear[Ti]["entanglement"]))
    max_magic_linear.append(np.max(data_linear[Ti]["magic"]))
    max_entanglement_gs_level.append(np.max(data_linear[Ti]["entanglement_gs_level"]))
    max_magic_gs_level.append(np.max(data_linear[Ti]["magic_gs_level"]))
    entanglement_integral_linear.append(
        (1 / Ti)
        * np.trapezoid(data_linear[Ti]["entanglement"], x=data_linear[Ti]["time_sub"])
    )
    entanglement_integral_gs_level.append(
        (1 / Ti)
        * np.trapezoid(
            data_linear[Ti]["entanglement_gs_level"], x=data_linear[Ti]["time_sub"]
        )
    )
    magic_integral_linear.append(
        (1 / Ti) * np.trapezoid(data_linear[Ti]["magic"], x=data_linear[Ti]["time_sub"])
    )
    magic_integral_gs_level.append(
        (1 / Ti)
        * np.trapezoid(data_linear[Ti]["magic_gs_level"], x=data_linear[Ti]["time_sub"])
    )


min_gap_LZR = []
max_entanglement_LZR = []
max_magic_LZR = []
entanglement_integral_LZR = []
magic_integral_LZR = []
for Ti in Tlist_LZR:
    min_gap_LZR.append(np.min(data_LZR[Ti]["gap"]))
    max_entanglement_LZR.append(np.max(data_LZR[Ti]["entanglement"]))
    max_magic_LZR.append(np.max(data_LZR[Ti]["magic"]))
    entanglement_integral_LZR.append(
        (1 / Ti)
        * np.trapezoid(data_LZR[Ti]["entanglement"], x=data_LZR[Ti]["time_sub"])
    )
    magic_integral_LZR.append(
        (1 / Ti) * np.trapezoid(data_LZR[Ti]["magic"], x=data_LZR[Ti]["time_sub"])
    )

Tlist_linear2 = sorted(data_linear2.keys())
Tlist_LZR2 = sorted(data_LZR2.keys())

min_gap_linear2 = []
max_entanglement_linear2 = []
max_magic_linear2 = []
max_entanglement_gs_level2 = []
max_magic_gs_level2 = []
entanglement_integral_linear2 = []
entanglement_integral_gs_level2 = []
magic_integral_linear2 = []
magic_integral_gs_level2 = []
for Ti in Tlist_linear2:
    min_gap_linear2.append(np.min(data_linear2[Ti]["gap"]))
    max_entanglement_linear2.append(np.max(data_linear2[Ti]["entanglement"]))
    max_magic_linear2.append(np.max(data_linear2[Ti]["magic"]))
    max_entanglement_gs_level2.append(np.max(data_linear2[Ti]["entanglement_gs_level"]))
    max_magic_gs_level2.append(np.max(data_linear2[Ti]["magic_gs_level"]))
    entanglement_integral_linear2.append(
        (1 / Ti)
        * np.trapezoid(data_linear2[Ti]["entanglement"], x=data_linear2[Ti]["time_sub"])
    )
    entanglement_integral_gs_level2.append(
        (1 / Ti)
        * np.trapezoid(
            data_linear2[Ti]["entanglement_gs_level"], x=data_linear2[Ti]["time_sub"]
        )
    )
    magic_integral_linear2.append(
        (1 / Ti)
        * np.trapezoid(data_linear2[Ti]["magic"], x=data_linear2[Ti]["time_sub"])
    )
    magic_integral_gs_level2.append(
        (1 / Ti)
        * np.trapezoid(
            data_linear2[Ti]["magic_gs_level"], x=data_linear2[Ti]["time_sub"]
        )
    )


min_gap_LZR2 = []
max_entanglement_LZR2 = []
max_magic_LZR2 = []
entanglement_integral_LZR2 = []
magic_integral_LZR2 = []
for Ti in Tlist_LZR2:
    min_gap_LZR2.append(np.min(data_LZR2[Ti]["gap"]))
    max_entanglement_LZR2.append(np.max(data_LZR2[Ti]["entanglement"]))
    max_magic_LZR2.append(np.max(data_LZR2[Ti]["magic"]))
    entanglement_integral_LZR2.append(
        (1 / Ti)
        * np.trapezoid(data_LZR2[Ti]["entanglement"], x=data_LZR2[Ti]["time_sub"])
    )
    magic_integral_LZR2.append(
        (1 / Ti) * np.trapezoid(data_LZR2[Ti]["magic"], x=data_LZR2[Ti]["time_sub"])
    )

# gap E_1 - E_0 at s = 1 (classical H_P, independent of N): the ground state
# breaks the weakest bond J_R, the first excited one of the two J_L bonds
JL, JR = 0.5, 0.45  # as in the build scripts
final_gap = 2 * (JL - JR)
theoretical_energy = -N + 2.45
theoretical_energy2 = -N2 + 2.45
final_energies = [data_LZR[Ti]["evo_energy"][-1] for Ti in Tlist_LZR]
final_energies2 = [data_LZR2[Ti]["evo_energy"][-1] for Ti in Tlist_LZR2]
errors = [final_energies[i] - theoretical_energy for i in range(len(final_energies))]
errors2 = [final_energies2[i] - theoretical_energy2 for i in range(len(final_energies2))]


def comparation_plot(graph_type):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax in (ax1, ax2):
        ax.grid(True)

    if graph_type == "min_gap":
        ax1.plot(
            Tlist_linear,
            min_gap_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax1.plot(
            Tlist_LZR,
            min_gap_LZR,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.set_xlabel("T")
        ax1.set_ylabel("Minimum Gap")
        ax1.legend()

        ax2.plot(
            Tlist_linear2,
            min_gap_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax2.plot(
            Tlist_LZR2,
            min_gap_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Minimum Gap vs T")
    elif graph_type == "final_energy":
        ax1.plot(
            Tlist_LZR,
            errors,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.axhline(
            final_gap,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=rf"Final gap $E_1 - E_0 = 2(J_L - J_R) = {final_gap:.2g}$",
        )
        if fit_LZR is not None:
            plot_fit(ax1, fit_LZR)
        ax1.set_yscale("log")
        ax1.set_xlabel("T")
        ax1.set_ylabel("Error in Energy at final time")
        ax1.legend()

        ax2.plot(
            Tlist_LZR2,
            errors2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.axhline(
            final_gap,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=rf"Final gap $E_1 - E_0 = 2(J_L - J_R) = {final_gap:.2g}$",
        )
        if fit_LZR2 is not None:
            plot_fit(ax2, fit_LZR2)
        ax2.set_yscale("log")
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Final Error in Energy vs T")
    elif graph_type == "max_entang":
        ax1.plot(
            Tlist_linear,
            max_entanglement_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax1.plot(
            Tlist_linear,
            max_entanglement_gs_level,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax1.plot(
            Tlist_LZR,
            max_entanglement_LZR,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.set_xlabel("T")
        ax1.set_ylabel("Maximum Entanglement")
        ax1.legend()

        ax2.plot(
            Tlist_linear2,
            max_entanglement_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax2.plot(
            Tlist_linear2,
            max_entanglement_gs_level2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax2.plot(
            Tlist_LZR2,
            max_entanglement_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Maximum Entanglement vs T")
    elif graph_type == "max_magic":
        ax1.plot(
            Tlist_linear,
            max_magic_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax1.plot(
            Tlist_linear,
            max_magic_gs_level,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax1.plot(
            Tlist_LZR,
            max_magic_LZR,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.set_xlabel("T")
        ax1.set_ylabel("Maximum Magic")
        ax1.legend()

        ax2.plot(
            Tlist_linear2,
            max_magic_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax2.plot(
            Tlist_linear2,
            max_magic_gs_level2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax2.plot(
            Tlist_LZR2,
            max_magic_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Maximum Magic vs T")
    elif graph_type == "entang_int":
        ax1.plot(
            Tlist_linear,
            entanglement_integral_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax1.plot(
            Tlist_linear,
            entanglement_integral_gs_level,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax1.plot(
            Tlist_LZR,
            entanglement_integral_LZR,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.set_xlabel("T")
        ax1.set_ylabel("Entanglement Integral")
        ax1.legend()

        ax2.plot(
            Tlist_linear2,
            entanglement_integral_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax2.plot(
            Tlist_linear2,
            entanglement_integral_gs_level2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax2.plot(
            Tlist_LZR2,
            entanglement_integral_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Entanglement Integral vs T")
    elif graph_type == "magic_int":
        ax1.plot(
            Tlist_linear,
            magic_integral_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax1.plot(
            Tlist_linear,
            magic_integral_gs_level,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax1.plot(
            Tlist_LZR,
            magic_integral_LZR,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax1.set_xlabel("T")
        ax1.set_ylabel("Magic Integral")
        ax1.legend()

        ax2.plot(
            Tlist_linear2,
            magic_integral_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule",
        )
        ax2.plot(
            Tlist_linear2,
            magic_integral_gs_level2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear schedule (ground state level)",
        )
        ax2.plot(
            Tlist_LZR2,
            magic_integral_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR schedule",
        )
        ax2.set_xlabel("T")
        ax2.legend()
        fig.suptitle("Magic Integral vs T")
    elif graph_type == "probs":
        times = data_LZR[T]["times"] / T
        for i in range(nlevels):
            ax1.plot(
                times,
                data_LZR[T][f"p{i}"],
                ".-",
                linewidth=1,
                markersize=4.5,
                label=f"p{i}",
            )

        ax1.set_xlabel(r"$t/T$")
        ax1.set_ylabel("Probabilities")
        ax1.legend()
        ax1.grid()

        times2 = data_LZR2[T2]["times"] / T2
        for i in range(nlevels):
            ax2.plot(
                times2,
                data_LZR2[T2][f"p{i}"],
                ".-",
                linewidth=1,
                markersize=4.5,
                label=f"p{i}",
            )
        ax2.set_xlabel(r"$t/T$")
        ax2.legend()
        ax2.grid()
        fig.suptitle("Probabilities vs Normalized Time")
        print(
            f"Final probabilities for T={T}: {[format(data_LZR[T]['p{}'.format(i)][-1], '.8f') for i in range(nlevels)]}"
        )
        print(
            f"Final probabilities for T2={T2}: {[format(data_LZR2[T2]['p{}'.format(i)][-1], '.8f') for i in range(nlevels)]}"
        )
    elif graph_type == "schedules":
        ax1.plot(
            data_LZR[T]["times"] / T,
            data_LZR[T]["schedule"],
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Schedule",
        )
        ax1.plot(
            data_LZR[T]["times"] / T,
            1 - data_LZR[T]["schedule"],
            ".-",
            linewidth=1,
            markersize=4.5,
            label="1 - Schedule",
        )
        ax1.set_xlabel(r"$t/T$")
        ax1.set_ylabel("Schedule")
        ax1.legend()
        ax1.grid()

        ax2.plot(
            data_LZR2[T2]["times"] / T2,
            data_LZR2[T2]["schedule"],
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Schedule",
        )
        ax2.plot(
            data_LZR2[T2]["times"] / T2,
            1 - data_LZR2[T2]["schedule"],
            ".-",
            linewidth=1,
            markersize=4.5,
            label="1 - Schedule",
        )
        ax2.set_xlabel(r"$t/T$")
        ax2.legend()
        ax2.grid()
        fig.suptitle("Schedules vs Normalized Time")
    elif graph_type == "spectrum":
        times = data_LZR[T]["times"] / T
        for i in range(nlevels):
            ax1.plot(
                times,
                data_LZR[T][f"e{i}"],
                ".-",
                linewidth=1,
                markersize=4.5,
                label=f"E{i}",
            )
        ax1.set_xlabel(r"$t/T$")
        ax1.set_ylabel("Energy")
        ax1.legend()
        ax1.grid()

        times2 = data_LZR2[T2]["times"] / T2
        for i in range(nlevels):
            ax2.plot(
                times2,
                data_LZR2[T2][f"e{i}"],
                ".-",
                linewidth=1,
                markersize=4.5,
                label=f"E{i}",
            )
        ax2.set_xlabel(r"$t/T$")
        ax2.legend()
        ax2.grid()
        fig.suptitle("Energy Spectrum vs Normalized Time")
    elif graph_type == "entang_evo":
        times_linear = data_linear[T]["time_sub"] / T
        entanglement_linear = data_linear[T]["entanglement"]
        entanglement_linear_gs = data_linear[T]["entanglement_gs_level"]
        times_LZR = data_LZR[T]["time_sub"] / T
        entanglement_LZR = data_LZR[T]["entanglement"]
        ax1.plot(
            times_linear,
            entanglement_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear",
        )
        ax1.plot(
            times_linear,
            entanglement_linear_gs,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear (ground state level)",
        )
        ax1.plot(
            times_LZR, entanglement_LZR, ".-", linewidth=1, markersize=4.5, label="LZR"
        )
        ax1.legend()
        ax1.set_xlabel(r"$t/T$")
        ax1.set_ylabel("Entanglement")
        ax1.grid()

        times_linear2 = data_linear2[T2]["time_sub"] / T2
        entanglement_linear2 = data_linear2[T2]["entanglement"]
        entanglement_linear_gs2 = data_linear2[T2]["entanglement_gs_level"]
        times_LZR2 = data_LZR2[T2]["time_sub"] / T2
        entanglement_LZR2 = data_LZR2[T2]["entanglement"]
        ax2.plot(
            times_linear2,
            entanglement_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear",
        )
        ax2.plot(
            times_linear2,
            entanglement_linear_gs2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear (ground state level)",
        )
        ax2.plot(
            times_LZR2,
            entanglement_LZR2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="LZR",
        )
        ax2.legend()
        ax2.set_xlabel(r"$t/T$")
        ax2.grid()
        fig.suptitle("Entanglement Evolution vs Normalized Time")
    elif graph_type == "magic_evo":
        times_linear = data_linear[T]["time_sub"] / T
        magic_linear = data_linear[T]["magic"]
        magic_linear_gs = data_linear[T]["magic_gs_level"]
        times_LZR = data_LZR[T]["time_sub"] / T
        magic_LZR = data_LZR[T]["magic"]
        ax1.plot(
            times_linear,
            magic_linear,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear",
        )
        ax1.plot(
            times_linear,
            magic_linear_gs,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear (ground state level)",
        )
        ax1.plot(times_LZR, magic_LZR, ".-", linewidth=1, markersize=4.5, label="LZR")
        ax1.legend()
        ax1.set_xlabel(r"$t/T$")
        ax1.set_ylabel("Magic")
        ax1.grid()

        times_linear2 = data_linear2[T2]["time_sub"] / T2
        magic_linear2 = data_linear2[T2]["magic"]
        magic_linear_gs2 = data_linear2[T2]["magic_gs_level"]
        times_LZR2 = data_LZR2[T2]["time_sub"] / T2
        magic_LZR2 = data_LZR2[T2]["magic"]
        ax2.plot(
            times_linear2,
            magic_linear2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear",
        )
        ax2.plot(
            times_linear2,
            magic_linear_gs2,
            ".-",
            linewidth=1,
            markersize=4.5,
            label="Linear (ground state level)",
        )
        ax2.plot(times_LZR2, magic_LZR2, ".-", linewidth=1, markersize=4.5, label="LZR")
        ax2.legend()
        ax2.set_xlabel(r"$t/T$")
        ax2.grid()
        fig.suptitle("Magic Evolution vs Normalized Time")

    if graph_type in [
        "min_gap",
        "final_energy",
        "max_entang",
        "max_magic",
        "entang_int",
        "magic_int",
    ]:
        ax1.set_title(f"Frustrated Ring file={tag+tag_T}, N={N}")
        ax2.set_title(f"Frustrated Ring file={tag2+tag_T2}, N={N2}")
    elif graph_type in [
        "probs",
        "schedules",
        "spectrum",
        "entang_evo",
        "magic_evo",
    ]:
        ax1.set_title(f"Frustrated Ring file={tag+tag_T}, N={N}, T={T}")
        ax2.set_title(f"Frustrated Ring file={tag2+tag_T2}, N={N2}, T={T2}")
        for ax in (ax1, ax2):
            ax.set_xlim(0, 1)

    plt.tight_layout()
    plt.show()


comparation_plot(graph_type)
if graph_type2 != "":
    comparation_plot(graph_type2)
if graph_type3 != "":
    comparation_plot(graph_type3)
if graph_type4 != "":
    comparation_plot(graph_type4)

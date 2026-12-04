"""
Final energy error vs resources over T (one point per T): scatter against
max magic, max entanglement, plateau heights, max p1 and max (1 - p0)
(MaxExcited); passes through s*
(CrossingPasses, error vs T, with the broken-line fit and T* of TStarvsN.py
if stored in the file), the (s_1, s_2) plateau map (PlateauMap) and s_1, s_2
against the speeds |ds/dt| of the three ramps (S1vsRampSlopes,
S2vsRampSlopes); maximum
magic against s_1, s_2 (MaxMagicvsPlateaus) and against the time at which it
is reached (MaxMagicvsTime); that time against s_1, s_2
(MaxMagicTimevsPlateaus) and against the start times of the two plateaus
(MaxMagicTimevsPlateauStarts, also coloured by T and by the maximum magic:
...ByT, ...ByMaxMagic); final error and maximum magic against the ramp
speeds (ErrorvsRampSlopes, MaxMagicvsRampSlopes); final error and maximum
magic against the fidelity curvature under static global x and z fields
(ErrorvsRobustness, MaxMagicvsRobustness).
The plots that mark the avoided crossing s* (dotted) also mark s_c
(dash-dot): the secondary minimum of the even-sector gap below s*, or its
inflection if there is no minimum yet, from free fermions at this N (none
for N = 7).
Input: merged QuantumResourcesvsT_N={N}_LZR{tag}.npz and, for the
robustness plots, FidelityRobustnessvsT_N={N}_LZR{tag}.npz (skipped if
missing). Set tag, N at the top.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.signal import argrelmax, argrelmin

from src.free_fermions_utils import NambuIsing1D
from src.tstar_fit import current_fit, plot_fit

tag = "_FF_bounded"  # "_FF", "_bounded", "_bounded_SA" or ""
tag_T = ""  # "_more_T" or ""
N = 13
# "magic" or "magic_filtered" (the latter only in the FF files)
magic_key = "magic"
# robustness plots: fidelity curvature g_a (False) or g_a / T^2 (True)
robustness_per_T2 = False

data = np.load(
    f"../../generated/FrustatedRing/QuantumResourcesvsT/QuantumResourcesvsT_N={N}_LZR"
    + tag
    + tag_T
    + ".npz"
)

# only the keys that are plotted are read from the file
patron = re.compile(r"^T=(\d+)_evo_energy$")
Tlist = sorted(int(m.group(1)) for m in map(patron.match, data.files) if m)


def plateau_heights(theta):
    """Plateau heights s_1..s_M of the LZS ansatz, decoded from theta as in
    SparseGRAPEModel (raw values with bounds_opt, sigmoid otherwise). The
    bounded runs are the ones with "bounded" in the tag."""
    theta = np.ravel(theta)
    M = (len(theta) - 1) // 3
    raw = theta[2 * M + 1 :]
    return raw if "bounded" in tag else 1.0 / (1.0 + np.exp(-raw))


def segment_durations(theta):
    """Durations of the 2M+1 segments of the LZS ansatz (ramp, plateau, ...,
    ramp) in units of T, decoded from theta as in SparseGRAPEModel (raw
    values with bounds_opt, softplus otherwise)."""
    theta = np.ravel(theta)
    M = (len(theta) - 1) // 3
    raw = theta[: 2 * M + 1]
    durations = raw if "bounded" in tag else np.logaddexp(0.0, raw)
    return durations / durations.sum()


# position of the avoided crossing: minimum of the gap over the (s, gap)
# samples of all the runs together, since s* does not depend on T
s_samples = np.concatenate([data[f"T={T}_schedule"] for T in Tlist])
gap_samples = np.concatenate([data[f"T={T}_gap"] for T in Tlist])
s_star = s_samples[np.argmin(gap_samples)]
print(f"s* = {s_star:.4f} (gap min = {gap_samples.min():.4g})")


def secondary_gap_point(N, s_star, n_points=4001):
    """Secondary feature of the even-sector gap E_1 - E_0 of H(s) below the
    avoided crossing (free fermions, frustrated ring with the couplings of the
    build scripts, J, JL, JR = 1, 0.5, 0.45). Returns ("minimum", s) at its
    local minimum (present from N ~ 21 on, it moves towards s = 1/2 as N
    grows); if there is none yet, ("inflection", s) where the gap is flattest
    (local maximum of dgap/ds < 0, a shoulder, as for N = 13); None if there
    is neither (N = 7). Only s in [0.3, s* - 0.05] is searched."""
    s = np.linspace(0.3, s_star - 0.05, n_points)
    model = NambuIsing1D.frustrated_ring(N)
    gap = np.array([np.diff(model.levels(1 - x, x, n_levels=2)[0])[0] for x in s])
    minima = argrelmin(gap, order=10)[0]
    if minima.size:
        return "minimum", s[minima[0]]
    maxima = argrelmax(np.gradient(gap, s), order=10)[0]
    if maxima.size:
        return "inflection", s[maxima[0]]
    return None


gap_feature = secondary_gap_point(N, s_star)
s_c = None if gap_feature is None else gap_feature[1]
if gap_feature is None:
    print("s_c: el gap no tiene mínimo secundario ni inflexión por debajo de s*")
    s_c_text = ""
else:
    print(f"s_c = {s_c:.4f} ({gap_feature[0]} of the gap)")
    # on a second line, so that the titles do not run into the colour bars
    s_c_text = "\n" + rf"dash-dot: $s_c={s_c:.3f}$" + (
        " (gap inflection)" if gap_feature[0] == "inflection" else " (gap minimum)"
    )
# text for the titles of the plots that mark s* and s_c
s_lines_text = rf", dotted: $s^*={s_star:.3f}$" + s_c_text


def mark_s_lines(ax, axis):
    """Dotted line at s* and dash-dot line at s_c (if there is one), vertical
    (axis="x") or horizontal (axis="y")."""
    line = ax.axvline if axis == "x" else ax.axhline
    line(s_star, color="gray", linestyle=":", linewidth=1, zorder=1)
    if s_c is not None:
        line(s_c, color="gray", linestyle="-.", linewidth=1, zorder=1)

energy_error = []
max_magic = []
max_magic_time = []
max_entanglement = []
plateaus = []
durations = []
max_plateau = []
plateau_difference = []
crossing_passes = []
max_p1 = []
max_excited = []
T_open = []
for T in Tlist:
    # error with respect to the instantaneous ground state at the final time
    energy_error.append(data[f"T={T}_evo_energy"][-1] - data[f"T={T}_e0"][-1])
    magic_t = data[f"T={T}_{magic_key}"]
    max_magic.append(np.max(magic_t))
    # magic is computed at the times time_sub (subsampled state grid)
    max_magic_time.append(data[f"T={T}_time_sub"][np.argmax(magic_t)] / T)
    max_entanglement.append(np.max(data[f"T={T}_entanglement"]))

    s_plateaus = plateau_heights(data[f"T={T}_theta"])
    plateaus.append(s_plateaus)
    durations.append(segment_durations(data[f"T={T}_theta"]))
    max_plateau.append(np.max(s_plateaus))
    plateau_difference.append(s_plateaus[-1] - s_plateaus[0])

    # times s(t) goes through s*: sign changes of s - s* (the exact zeros
    # are dropped, so a plateau sitting on s* is not counted twice)
    side = np.sign(data[f"T={T}_schedule"] - s_star)
    side = side[side != 0]
    crossing_passes.append(np.count_nonzero(np.diff(side)))

    max_p1.append(np.max(data[f"T={T}_p1"]))
    # population out of the ground state (p0: lowest level, even sector)
    max_excited.append(np.max(1.0 - data[f"T={T}_p0"]))
    if not np.isclose(data[f"T={T}_schedule"][-1], 1.0):
        T_open.append(T)

if T_open:
    print(
        f"Aviso: el schedule no termina en 1 para T = {T_open}; ahí e0[-1] no es "
        "la energía fundamental del Hamiltoniano problema."
    )

path = f"../../images/FrustatedRing/FinalEnergyvsQuantumResources/N={N}_LZR{tag}{tag_T}/"
if not os.path.exists(path):
    os.makedirs(path)

resources = {
    "MaxMagic": (max_magic, "Maximum Magic"),
    "MaxEntanglement": (max_entanglement, "Maximum Entanglement"),
    "MaxPlateau": (max_plateau, r"Maximum plateau height $\max(s_1, s_2)$"),
    "PlateauDifference": (plateau_difference, r"Plateau height difference $s_2 - s_1$"),
    "MaxP1": (max_p1, r"Maximum first excited state population $\max_t\, p_1$"),
    "MaxExcited": (max_excited, r"Maximum excited population $\max_t\,(1 - p_0)$"),
}
for name, (resource, xlabel) in resources.items():
    plt.figure(figsize=(7, 5))
    plt.scatter(
        resource,
        energy_error,
        c=Tlist,
        cmap="viridis",
        s=22,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    plt.colorbar(label="T")
    plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel("Error in Energy at final time")
    plt.title(f"N={N}, LZR{tag + tag_T}")
    plt.grid()

    filename = f"{path}{name}.png"
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    print(f"Guardado: {filename}")

# the number of passes is an integer, so it goes in the colour (one category
# per value) and T on the x axis; fixed colours so that every N matches
pass_colors = {1: "tab:blue", 3: "tab:orange", 0: "tab:green"}
other_colors = iter(["tab:red", "tab:purple", "tab:brown", "tab:pink"])
Tarr = np.array(Tlist)
error_arr = np.array(energy_error)
passes_arr = np.array(crossing_passes)
plt.figure(figsize=(7, 5))
for n in sorted(set(crossing_passes)):
    mask = passes_arr == n
    plt.scatter(
        Tarr[mask],
        error_arr[mask],
        color=pass_colors.get(n) or next(other_colors),
        s=22,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
        label=f"{n} pass" + ("" if n == 1 else "es"),
    )
# gap E_1 - E_0 at s = 1 (classical H_P, independent of N): the ground state
# breaks the weakest bond J_R, the first excited one of the two J_L bonds
JL, JR = 0.5, 0.45  # as in the build scripts
final_gap = 2 * (JL - JR)
plt.axhline(
    final_gap,
    color="gray",
    linestyle="--",
    linewidth=1,
    label=rf"Final gap $E_1 - E_0 = 2(J_L - J_R) = {final_gap:.2g}$",
)
# broken-line fit of the error and T*, if TStarvsN.py stored it
fit = current_fit(data)
if fit is not None:
    plot_fit(plt.gca(), fit)
plt.legend(title=rf"Passes through $s^*={s_star:.3f}$")
plt.yscale("log")
plt.xlabel("T")
plt.ylabel("Error in Energy at final time")
plt.title(f"N={N}, LZR{tag + tag_T}")
plt.grid()

filename = f"{path}CrossingPasses.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# map of the plateau heights (s_1, s_2), coloured by the final energy error:
# above the diagonal the schedule is monotonic, below it goes back
s_1, s_2 = np.array(plateaus).T
plt.figure(figsize=(6.5, 5.5))
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, zorder=1)
mark_s_lines(plt.gca(), "x")
mark_s_lines(plt.gca(), "y")
plt.scatter(
    s_1,
    s_2,
    c=energy_error,
    cmap="viridis_r",
    norm=LogNorm(),
    s=22,
    edgecolors="white",
    linewidths=0.4,
    zorder=3,
)
plt.colorbar(label="Error in Energy at final time")
# small margin: the bounded optimizer often leaves a height exactly at 0 or 1
plt.xlim(-0.03, 1.03)
plt.ylim(-0.03, 1.03)
plt.gca().set_aspect("equal")
plt.xlabel(r"First plateau height $s_1$")
plt.ylabel(r"Second plateau height $s_2$")
plt.title(f"N={N}, LZR{tag + tag_T}" + s_lines_text)
plt.grid()

filename = f"{path}PlateauMap.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# speeds |ds/dt| of the ramps into the first plateau (0 -> s_1), into the
# second (s_1 -> s_2) and out of it (s_2 -> 1). Physical time, not t/T:
# here every point has a different T, and the speed at which s* is crossed
# is ds/dt
durations_arr = np.array(durations) * Tarr[:, None]
with np.errstate(divide="ignore"):
    ramps = [
        (s_1 / durations_arr[:, 0], r"Speed of the ramp $0 \to s_1$, $|ds/dt|$"),
        (np.abs(s_2 - s_1) / durations_arr[:, -3], r"Speed of the ramp $s_1 \to s_2$, $|ds/dt|$"),
        ((1.0 - s_2) / durations_arr[:, -1], r"Speed of the ramp $s_2 \to 1$, $|ds/dt|$"),
    ]
# the shortest T give almost instantaneous ramps (speeds up to ~1e10, or a
# jump of zero duration): they are left out so that the rest can be seen
max_speed = 1.0
fast = np.any([x > max_speed for x, _ in ramps], axis=0)
if fast.any():
    print(f"Aviso: |ds/dt| > {max_speed} para T = {Tarr[fast].tolist()}; no se dibujan.")
# the ramp s_1 -> s_2 goes back (s_2 < s_1) or forward: marker
back = s_2 < s_1
markers = [(back, "o", r"$s_2 < s_1$ (goes back)"), (~back, "^", r"$s_2 > s_1$")]


def plot_against_ramps(y, ylabel, c, cmap, cnorm, clabel):
    """One panel per ramp, y against its speed (log axis, the fast points
    left out), coloured by c, with the direction of the ramp s_1 -> s_2 in the
    marker. Returns the figure and the axes."""
    fig, axes = plt.subplots(1, len(ramps), figsize=(16, 5), sharey=True)
    for ax, (x, xlabel) in zip(axes, ramps):
        for direction, marker, _ in markers:
            mask = direction & ~fast
            points = ax.scatter(
                x[mask],
                y[mask],
                c=c[mask],
                cmap=cmap,
                norm=cnorm,
                marker=marker,
                s=22,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.grid()
    axes[0].set_ylabel(ylabel)
    # grey markers in the legend: the colour of the points is c. Below the
    # panels, so that it covers no points
    fig.legend(
        handles=[
            plt.Line2D([], [], marker=marker, color="gray", linestyle="", label=label)
            for _, marker, label in markers
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, 0.02),
        ncol=3,
    )
    fig.colorbar(points, ax=axes, label=clabel)
    return fig, axes


# each plateau height against the ramp speeds, coloured by the final energy
# error, one figure per plateau
norm_fast = LogNorm(vmin=error_arr[~fast].min(), vmax=error_arr[~fast].max())
for name, s_plateau, ylabel in [
    ("S1", s_1, r"First plateau height $s_1$"),
    ("S2", s_2, r"Second plateau height $s_2$"),
]:
    fig, axes = plot_against_ramps(
        s_plateau, ylabel, error_arr, "viridis_r", norm_fast,
        "Error in Energy at final time",
    )
    for ax in axes:
        mark_s_lines(ax, "y")
    axes[0].set_ylim(-0.03, 1.03)
    fig.suptitle(f"N={N}, LZR{tag + tag_T}" + s_lines_text)

    filename = f"{path}{name}vsRampSlopes.png"
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    print(f"Guardado: {filename}")

# maximum magic against the plateau heights and against the time at which it
# is reached, coloured by the final energy error: which schedule variables
# tell the groups of the MaxMagic plot apart
max_magic_arr = np.array(max_magic)
norm = LogNorm(vmin=error_arr.min(), vmax=error_arr.max())
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, (s_plateau, xlabel) in zip(
    axes, [(s_1, r"First plateau height $s_1$"), (s_2, r"Second plateau height $s_2$")]
):
    mark_s_lines(ax, "x")
    points = ax.scatter(
        s_plateau,
        max_magic_arr,
        c=energy_error,
        cmap="viridis_r",
        norm=norm,
        s=22,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(xlabel)
    ax.grid()
axes[0].set_ylabel("Maximum Magic")
fig.colorbar(points, ax=axes, label="Error in Energy at final time")
fig.suptitle(f"N={N}, LZR{tag + tag_T}" + s_lines_text)

filename = f"{path}MaxMagicvsPlateaus.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

plt.figure(figsize=(7, 5))
plt.scatter(
    max_magic_time,
    max_magic_arr,
    c=energy_error,
    cmap="viridis_r",
    norm=norm,
    s=22,
    edgecolors="white",
    linewidths=0.4,
    zorder=3,
)
plt.colorbar(label="Error in Energy at final time")
plt.xlim(0, 1)
plt.xlabel(r"Time of the maximum magic $t/T$")
plt.ylabel("Maximum Magic")
plt.title(f"N={N}, LZR{tag + tag_T}")
plt.grid()

filename = f"{path}MaxMagicvsTime.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# time of the maximum magic against the plateau heights, coloured by the
# final energy error
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, (s_plateau, xlabel) in zip(
    axes, [(s_1, r"First plateau height $s_1$"), (s_2, r"Second plateau height $s_2$")]
):
    mark_s_lines(ax, "x")
    points = ax.scatter(
        s_plateau,
        max_magic_time,
        c=energy_error,
        cmap="viridis_r",
        norm=norm,
        s=22,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(xlabel)
    ax.grid()
axes[0].set_ylim(0, 1)
axes[0].set_ylabel(r"Time of the maximum magic $t/T$")
fig.colorbar(points, ax=axes, label="Error in Energy at final time")
fig.suptitle(f"N={N}, LZR{tag + tag_T}" + s_lines_text)

filename = f"{path}MaxMagicTimevsPlateaus.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# time of the maximum magic against the time at which each plateau starts
# (t/T), coloured by the final energy error; dashed: maximum at the start of
# the plateau. Segments: [ramp 0 -> s_1, plateau s_1, ramp s_1 -> s_2,
# plateau s_2, ramp s_2 -> 1]
segment_starts = np.cumsum(np.array(durations), axis=1) - np.array(durations)
plateau_starts = [
    (segment_starts[:, 1], r"Start of the first plateau $t/T$"),
    (segment_starts[:, 3], r"Start of the second plateau $t/T$"),
]
# one figure per colouring: (file name suffix, colour values, cmap, norm, label).
# Maximum magic: colour range from the 1st to the 99th percentile, since a few
# short-T outliers (up to ~4.6 for N=13) would squeeze the two main groups
magic_norm = plt.Normalize(*np.percentile(max_magic_arr, [1, 99]))
colourings = [
    ("", error_arr, "viridis_r", norm, "Error in Energy at final time"),
    ("ByT", Tarr, "viridis", plt.Normalize(Tarr.min(), Tarr.max()), "T"),
    ("ByMaxMagic", max_magic_arr, "plasma", magic_norm, "Maximum Magic (clipped at the 1st/99th percentiles)"),
]
for suffix, c, cmap, cnorm, clabel in colourings:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (t_start, xlabel) in zip(axes, plateau_starts):
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, zorder=1)
        points = ax.scatter(
            t_start,
            max_magic_time,
            c=c,
            cmap=cmap,
            norm=cnorm,
            s=22,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel(xlabel)
        ax.grid()
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(r"Time of the maximum magic $t/T$")
    fig.colorbar(points, ax=axes, label=clabel, extend="both" if cnorm is magic_norm else "neither")
    fig.suptitle(f"N={N}, LZR{tag + tag_T}, dashed: maximum at the start of the plateau")

    filename = f"{path}MaxMagicTimevsPlateauStarts{suffix}.png"
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    print(f"Guardado: {filename}")

# final energy error against the ramp speeds, coloured by T: whether the
# precision depends on how fast the ramps go
fig, axes = plot_against_ramps(
    error_arr, "Error in Energy at final time", Tarr, "viridis",
    plt.Normalize(Tarr[~fast].min(), Tarr[~fast].max()), "T",
)
axes[0].set_yscale("log")
fig.suptitle(f"N={N}, LZR{tag + tag_T}")

filename = f"{path}ErrorvsRampSlopes.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# maximum magic against the ramp speeds, coloured by the final energy error:
# whether the speeds tell the groups of the MaxMagic plot apart
fig, axes = plot_against_ramps(
    max_magic_arr, "Maximum Magic", error_arr, "viridis_r", norm_fast,
    "Error in Energy at final time",
)
fig.suptitle(f"N={N}, LZR{tag + tag_T}")

filename = f"{path}MaxMagicvsRampSlopes.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")

# robustness against a static global field V = lambda sum_i sigma^a_i, a = x, z
# (FidelityRobustnessvsT build, spin basis, full 2^N): to second order the
# overlap with the unperturbed final state is F ~ 1 - lambda^2 g_a, with
# g_a = 1^T Re(G_aa) 1 the block sum of the local G over the sites of axis a.
# The build reads the schedules of QuantumResourcesvsT_N={N}_LZR{tag}.npz
# (no tag_T), so it is only used with tag_T = ""; only the T in both files
# are plotted
robustness_file = (
    "../../generated/FrustatedRing/FidelityRobustnessvsT/"
    f"FidelityRobustnessvsT_N={N}_LZR{tag}.npz"
)
if tag_T or not os.path.exists(robustness_file):
    print(
        f"Aviso: no hay robustez para N={N}, LZR{tag + tag_T} ({robustness_file}); "
        "no se dibujan ErrorvsRobustness ni MaxMagicvsRobustness."
    )
else:
    robustness_data = np.load(robustness_file)
    in_both = np.array([f"T={T}_G" in robustness_data.files for T in Tlist])
    if not in_both.all():
        print(f"Aviso: sin robustez para T = {Tarr[~in_both].tolist()}; no se dibujan.")
    robustness_axes = ["x", "z"]
    curvature = {a: np.full(len(Tlist), np.nan) for a in robustness_axes}
    for k, T in enumerate(Tlist):
        if not in_both[k]:
            continue
        G_real = robustness_data[f"T={T}_G"].real
        labels = robustness_data[f"T={T}_labels"].astype(str)
        for a in robustness_axes:
            sites = np.char.startswith(labels, f"{a}_")
            curvature[a][k] = G_real[np.ix_(sites, sites)].sum()
            if robustness_per_T2:
                curvature[a][k] /= T**2

    def curvature_label(a):
        return f"Fidelity curvature $g_{a}" + (" / T^2$" if robustness_per_T2 else "$")

    T_norm = plt.Normalize(Tarr[in_both].min(), Tarr[in_both].max())
    for name, y, ylabel, ylog in [
        ("ErrorvsRobustness", error_arr, "Error in Energy at final time", True),
        ("MaxMagicvsRobustness", max_magic_arr, "Maximum Magic", False),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
        for ax, a in zip(axes, robustness_axes):
            points = ax.scatter(
                curvature[a][in_both],
                y[in_both],
                c=Tarr[in_both],
                cmap="viridis",
                norm=T_norm,
                s=22,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
            ax.set_xscale("log")
            ax.set_xlabel(curvature_label(a))
            ax.set_title(f"Field along {a}")
            ax.grid()
        if ylog:
            axes[0].set_yscale("log")
        axes[0].set_ylabel(ylabel)
        fig.colorbar(points, ax=axes, label="T")
        fig.suptitle(
            f"N={N}, LZR{tag + tag_T}: static global field "
            r"$H(t) \to H(t) + \lambda \sum_i \sigma^a_i$, a = x, z" + "\n"
            r"$F(\lambda) = |\langle\psi_0(T)|\psi_\lambda(T)\rangle|^2 \approx 1 - \lambda^2 g_a$,"
            r"  $g_a = \sum_{ij} \mathrm{Re}\, G_{a_i a_j}$",
            y=1.1,
        )

        filename = f"{path}{name}.png"
        plt.savefig(filename, dpi=200, bbox_inches="tight")
        print(f"Guardado: {filename}")

plt.show()

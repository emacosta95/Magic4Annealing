"""
Final populations against T under white noise, one curve per value of Gamma
(units of J) plus the noiseless one; rows: observables, columns: LZR and
linear schedules (shared axes), one figure per noise axis. Input:
WhiteNoisevsT_N={N}_LZR{tag}.npz (build/FrustatedRing/WhiteNoisevsT/
run_white_noise.py + merge_white_noise.py). Run from graphs/FrustatedRing/.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np

tag = "_FF_bounded"  # tag of the merged file
N = 7
gamma_stride = 3  # plot every gamma_stride-th Gamma of the grid (3: one per decade)

# rows of each figure; along x, ground_symmetric = ground_space (S^x keeps
# the state in Pi = +1) and pi_plus = 1 (not saved)
observables = {
    "x": ["ground_space", "final_state"],
    "z": ["ground_space", "ground_symmetric", "final_state", "pi_plus"],
}
ylabels = {
    "ground_space": "Ground-space\npopulation",
    "ground_symmetric": "Symmetric ground\nstate population",
    "final_state": "Fidelity with the\nnoiseless final state",
    "pi_plus": r"$\Pi = +1$ population",
}
schedules = {"LZR schedule": "", "Linear schedule": "_linear"}  # key suffixes

# only the means, SEs and noiseless values are read (np.load is lazy)
data = np.load(
    f"../../generated/FrustatedRing/WhiteNoisevsT/WhiteNoisevsT_N={N}_LZR{tag}.npz"
)
Tlist = sorted(
    {int(m.group(1)) for k in data.files if (m := re.match(r"^T=(\d+)_", k))}
)
Ts = np.array(Tlist)


def get(T, key):
    return np.asarray(data[f"T={T}_{key}"])


def stack(key):
    """(n_T, ...) array of `key` over T."""
    return np.array([get(T, key) for T in Tlist])


gammas = get(Tlist[0], "gammas")
if not all(np.array_equal(get(T, "gammas"), gammas) for T in Tlist):
    raise ValueError("the grid of Gamma is not the same for every T")
selected = np.arange(len(gammas))[::gamma_stride]
# ordered but multi-hue (plasma: blue = weak noise -> magenta -> orange =
# strong noise), so that neighbouring values of Gamma are told apart; cut
# before the pale yellow end, which is hard to see on white
colors = plt.cm.plasma(np.linspace(0.0, 0.85, len(selected)))
axes_saved = [str(a) for a in get(Tlist[0], "axes")]

for axis in axes_saved:
    names = observables[axis]
    fig, panels = plt.subplots(
        len(names), 2, figsize=(11, 2.8 * len(names) + 1.2),
        sharex=True, sharey=True, squeeze=False,
    )
    for row, obs in enumerate(names):
        for col, (schedule, suffix) in enumerate(schedules.items()):
            ax = panels[row, col]
            noiseless = stack(f"population_noiseless_{obs}{suffix}")[:, 0]
            # dashed and on top: the weakest noise lies on top of it otherwise
            ax.plot(
                Ts, noiseless, color="k", linestyle="--", linewidth=1.2,
                zorder=5, label=r"$\Gamma = 0$",
            )
            mean = stack(f"population_{obs}_{axis}_mean{suffix}")  # (n_T, n_gammas)
            sem = stack(f"population_{obs}_{axis}_sem{suffix}")
            for color, g in zip(colors, selected):
                ax.plot(
                    Ts, mean[:, g], color=color, linewidth=1.5,
                    label=rf"$\Gamma$ = {gammas[g]:.0e} J",
                )
                # mean +- 1 standard error over the trajectories
                ax.fill_between(
                    Ts, mean[:, g] - sem[:, g], mean[:, g] + sem[:, g],
                    color=color, alpha=0.25, linewidth=0,
                )
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.4)
            if row == 0:
                ax.set_title(schedule)
            if row == len(names) - 1:
                ax.set_xlabel("T")
            if col == 0:
                ax.set_ylabel(ylabels[obs])
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=min(len(labels), 8),
        bbox_to_anchor=(0.5, 0.0), fontsize=9,
    )
    fig.suptitle(
        rf"$\xi(t) \sum_i \sigma^{axis}_i$,  "
        rf"$\langle \xi(t) \xi(t') \rangle = \Gamma \delta(t - t')$,  N={N}, "
        rf"LZR{tag}; bands: $\pm$1 standard error",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))

    path = f"../../images/FrustatedRing/WhiteNoise/N={N}_LZR{tag}/Global{axis.upper()}/"
    os.makedirs(path, exist_ok=True)
    filename = "PopulationvsT.png"
    plt.savefig(f"{path}{filename}", dpi=200, bbox_inches="tight")
    print(f"Guardado: {path}{filename}")

plt.show()

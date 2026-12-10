"""
Maps in the (T, Gamma) plane of the final populations under white noise:
LZR, linear, and their difference LZR - linear (hatched where it is within
n_sigma standard errors of the paired, per-trajectory difference). Rows:
observables; one figure per noise axis. Input: WhiteNoisevsT_N={N}_LZR{tag}.npz
(build/FrustatedRing/WhiteNoisevsT/run_white_noise.py + merge_white_noise.py).
Run from graphs/FrustatedRing/.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

tag = "_FF_bounded"  # tag of the merged file
N = 7
n_sigma = 2  # hatched: |LZR - linear| < n_sigma standard errors

# rows of each figure; along x, ground_symmetric = ground_space (S^x keeps
# the state in Pi = +1) and pi_plus = 1 (not saved)
observables = {
    "x": ["ground_space", "final_state"],
    "z": ["ground_space", "ground_symmetric", "final_state", "pi_plus"],
}
ylabels = {
    "ground_space": "Ground-space population",
    "ground_symmetric": "Symmetric ground state",
    "final_state": "Noiseless final state",
    "pi_plus": r"$\Pi = +1$ sector",
}

data = np.load(
    f"../../generated/FrustatedRing/WhiteNoisevsT/WhiteNoisevsT_N={N}_LZR{tag}.npz"
)
Tlist = sorted(
    {int(m.group(1)) for k in data.files if (m := re.match(r"^T=(\d+)_", k))}
)
Ts = np.array(Tlist, dtype=float)


def get(T, key):
    return np.asarray(data[f"T={T}_{key}"])


gammas = get(Tlist[0], "gammas")
if not all(np.array_equal(get(T, "gammas"), gammas) for T in Tlist):
    raise ValueError("the grid of Gamma is not the same for every T")
axes_saved = [str(a) for a in get(Tlist[0], "axes")]


def edges(centers, log=False):
    """Cell edges around the centers (geometric midpoints if log)."""
    c = np.log(centers) if log else np.asarray(centers, dtype=float)
    mid = (c[1:] + c[:-1]) / 2
    e = np.concatenate(([c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]))
    return np.exp(e) if log else e


T_edges, gamma_edges = edges(Ts), edges(gammas, log=True)


def maps(obs, axis):
    """(n_T, n_gammas) arrays: LZR mean, linear mean, mean of the paired
    difference and its standard error. The LZR and linear trajectories with
    the same index share the noise, so the error of the difference comes from
    the per-trajectory differences, not from the two separate SEs."""
    lzr = np.zeros((len(Tlist), len(gammas)))
    linear, diff, diff_sem = np.zeros_like(lzr), np.zeros_like(lzr), np.zeros_like(lzr)
    for t, T in enumerate(Tlist):
        lzr[t] = get(T, f"population_{obs}_{axis}_mean")
        linear[t] = get(T, f"population_{obs}_{axis}_mean_linear")
        d = get(T, f"population_{obs}_{axis}").astype(float) - get(
            T, f"population_{obs}_{axis}_linear"
        ).astype(float)  # (n_gammas, L)
        diff[t] = d.mean(axis=1)
        diff_sem[t] = d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])
    return lzr, linear, diff, diff_sem


for axis in axes_saved:
    names = observables[axis]
    fig, panels = plt.subplots(
        len(names), 3, figsize=(15, 3.4 * len(names) + 0.8),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    for row, obs in enumerate(names):
        lzr, linear, diff, diff_sem = maps(obs, axis)

        # LZR and linear on a common sequential scale (viridis: perceptually
        # uniform over the full lightness range, and no hue shared with the
        # red-blue difference panel)
        vmin, vmax = min(lzr.min(), linear.min()), max(lzr.max(), linear.max())
        for col, (values, title) in enumerate(
            ((lzr, "LZR schedule"), (linear, "Linear schedule"))
        ):
            ax = panels[row, col]
            mesh = ax.pcolormesh(
                T_edges, gamma_edges, values.T, cmap="viridis", vmin=vmin, vmax=vmax
            )
            if row == 0:
                ax.set_title(title)
        fig.colorbar(mesh, ax=panels[row, :2], label=ylabels[obs], pad=0.01)

        # difference: diverging scale centered at 0 (blue: LZR higher)
        ax = panels[row, 2]
        limit = max(np.abs(diff).max(), 1e-12)
        mesh = ax.pcolormesh(
            T_edges, gamma_edges, diff.T, cmap="RdBu",
            norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit),
        )
        if len(Tlist) > 1:
            # hatched where the difference is not significant (no zero
            # contour: where the noise dominates it only follows the
            # statistical fluctuations; the sign is given by the color)
            not_significant = (np.abs(diff) < n_sigma * diff_sem).astype(float)
            ax.contourf(
                Ts, gammas, not_significant.T, levels=[0.5, 1.5], colors="none",
                hatches=["///"],
            )
        fig.colorbar(mesh, ax=ax, label="LZR - linear", pad=0.01)
        if row == 0:
            ax.set_title(rf"LZR - linear (hatched: $< {n_sigma}$ SE)")

        for ax in panels[row]:
            ax.set_yscale("log")
        panels[row, 0].set_ylabel(r"$\Gamma$ / J")
    for ax in panels[-1]:
        ax.set_xlabel("T")
    fig.suptitle(
        rf"$\xi(t) \sum_i \sigma^{axis}_i$,  "
        rf"$\langle \xi(t) \xi(t') \rangle = \Gamma \delta(t - t')$,  N={N}, "
        rf"LZR{tag}",
        fontsize=11,
    )

    path = f"../../images/FrustatedRing/WhiteNoise/N={N}_LZR{tag}/Global{axis.upper()}/"
    os.makedirs(path, exist_ok=True)
    filename = "PopulationMap.png"
    plt.savefig(f"{path}{filename}", dpi=200, bbox_inches="tight")
    print(f"Guardado: {path}{filename}")

plt.show()

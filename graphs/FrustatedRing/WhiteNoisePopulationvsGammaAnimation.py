"""
mp4 over T of the final populations against the white-noise strength Gamma
(log scale, units of J), LZR and linear schedules, one panel per observable,
one video per noise axis. Input: WhiteNoisevsT_N={N}_LZR{tag}.npz
(build/FrustatedRing/WhiteNoisevsT/run_white_noise.py + merge_white_noise.py).
Run from graphs/FrustatedRing/; set tag, N, T_step at the top.
"""

import os
import re
import shutil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

tag = "_FF_bounded"  # tag of the merged file
N = 7
T_step = 1  # one frame every T_step values of T in the file

# panels of each video; along x, ground_symmetric = ground_space (S^x keeps
# the state in Pi = +1) and pi_plus = 1 (not saved)
observables = {
    "x": ["ground_space", "final_state"],
    "z": ["ground_space", "ground_symmetric", "final_state", "pi_plus"],
}
ylabels = {
    "ground_space": "Ground-space population",
    "ground_symmetric": "Population of the symmetric ground state",
    "final_state": "Fidelity with the noiseless final state",
    "pi_plus": r"Population of the $\Pi = +1$ sector",
}
curves = {"LZR schedule": "", "Linear schedule": "_linear"}  # key suffixes

duration = 30  # seconds of video; the frame rate is (number of T) / duration

# mp4 needs ffmpeg: the one on PATH, or the binary shipped by imageio-ffmpeg
if shutil.which("ffmpeg") is None:
    import imageio_ffmpeg

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# only the means, SEs and noiseless values are read (np.load is lazy: the
# per-trajectory arrays are never decompressed)
data = np.load(
    f"../../generated/FrustatedRing/WhiteNoisevsT/WhiteNoisevsT_N={N}_LZR{tag}.npz"
)
Tlist = sorted(
    {int(m.group(1)) for k in data.files if (m := re.match(r"^T=(\d+)_", k))}
)[::T_step]
fps = len(Tlist) / duration
axes_saved = [str(a) for a in data[f"T={Tlist[0]}_axes"]]


def get(T, key):
    return np.asarray(data[f"T={T}_{key}"])


for axis in axes_saved:
    names = observables[axis]
    n_rows = int(np.ceil(len(names) / 2))
    height = 4.2 * n_rows + 1.7  # inches
    fig, panels = plt.subplots(
        n_rows, 2, figsize=(11, height), squeeze=False
    )
    panels = panels.ravel()
    # margins in inches, the same for 1 or 2 rows of panels: x label below,
    # two-line title above
    fig.subplots_adjust(
        bottom=0.75 / height, top=1 - 0.95 / height, hspace=0.3, wspace=0.25
    )

    def animate(i):
        T = Tlist[i]
        gammas = get(T, "gammas")
        for ax, obs in zip(panels, names):
            ax.clear()
            for k, (name, suffix) in enumerate(curves.items()):
                mean = get(T, f"population_{obs}_{axis}_mean{suffix}")
                sem = get(T, f"population_{obs}_{axis}_sem{suffix}")
                noiseless = float(get(T, f"population_noiseless_{obs}{suffix}")[0])
                ax.plot(
                    gammas, mean, "o-", markersize=3, linewidth=1.5,
                    color=f"C{k}", label=rf"{name}, $\Gamma = 0$: {noiseless:.3f}",
                )
                # mean +- 1 standard error over the trajectories
                ax.fill_between(
                    gammas, mean - sem, mean + sem, color=f"C{k}", alpha=0.25,
                    linewidth=0,
                )
                ax.axhline(noiseless, color=f"C{k}", linestyle="--", linewidth=1)
            ax.set_xscale("log")
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel(r"$\Gamma$ / J")
            ax.set_ylabel(ylabels[obs])
            ax.grid(alpha=0.4)
            ax.legend(loc="lower left", fontsize=8)
        for ax in panels[len(names):]:
            ax.axis("off")
        fig.suptitle(
            rf"$H = (1 - s) H_D + s H_P + \xi(t) \sum_i \sigma^{axis}_i$,  "
            rf"$\langle \xi(t) \xi(t') \rangle = \Gamma \delta(t - t')$,  "
            rf"N={N}, T={T}, LZR{tag}"
            "\n"
            rf"{int(get(T, 'n_trajectories')[0])} trajectories; "
            "bands: $\\pm$1 standard error; dashed: noiseless",
            fontsize=10,
        )

    ani = animation.FuncAnimation(fig, animate, frames=len(Tlist))

    path = f"../../images/FrustatedRing/WhiteNoise/N={N}_LZR{tag}/Global{axis.upper()}/"
    os.makedirs(path, exist_ok=True)
    filename = "PopulationvsGamma.mp4"
    ani.save(f"{path}{filename}", writer=animation.FFMpegWriter(fps=fps), dpi=150)
    plt.close(fig)
    print(f"Guardado: {path}{filename}")

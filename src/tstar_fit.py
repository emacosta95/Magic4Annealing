"""
T* of a QuantumResourcesvsT run: the annealing time from which the final
energy error err(T) = evo_energy(T) - E_0(s = 1) stops decreasing.

err(T) first drops very fast (small T), then decays roughly exponentially
(with intermediate plateaus) and finally stabilizes at a noisy floor. A
continuous broken line with three segments in log scale is fitted to the
whole curve by least squares,

    log err(T) = log E_floor + b * max(T* - T, 0) + (b1 - b) * max(T1 - T, 0),

    b1 >= b >= 0: slope b1 up to T1 (initial drop), b from T1 to T*
    (exponential decay), flat after T* (floor).

Both breakpoints are scanned on a fine grid (for each pair the other three
parameters are a linear least-squares problem). The first segment absorbs
the initial drop, which a single slope would otherwise have to share with
the exponential decay, moving T* to smaller T. If a third segment does not
lower the residual, the fit is the two-segment one (T1 = T*, b1 = b). Using
the whole curve, the fit is not fooled by the noise of the floor or by the
intermediate plateaus. T* is where the decay meets the floor (the corner of
the fit): where the approach is rounded, err(T*) is still somewhat above the
floor. The uncertainty of T* is the standard deviation over a bootstrap of
the (T, err) points (statistical only).

The result is stored in the merged QuantumResourcesvsT_N={N}_LZR{tag}.npz
itself, under the keys "fit_*" (fit_Tstar, fit_Tstar_err, fit_floor,
fit_rate, fit_T1, fit_rate1, fit_T: the T values that were fitted, to tell a
stale fit), and the error-vs-T plots draw it when it is there and still
matches the file. Written by graphs/FrustatedRing/TStarvsN.py.
"""

import os
import re
import shutil
import zipfile

import numpy as np

FIT_PREFIX = "fit_"
# keys of the current fit model: a stored fit without any of them is an older
# model and is redone
FIT_KEYS = ("Tstar", "Tstar_err", "floor", "rate", "T1", "rate1", "T")
_T_ENERGY = re.compile(r"^T=(\d+)_evo_energy$")


def final_energy_errors(data):
    """(T [n], err [n]) of a merged file (open npz or dict), sorted by T:
    err = evo_energy[-1] - e0[-1], the final energy above the ground state."""
    Tlist = sorted(int(m.group(1)) for m in map(_T_ENERGY.match, data.keys()) if m)
    err = np.array([data[f"T={T}_evo_energy"][-1] - data[f"T={T}_e0"][-1] for T in Tlist])
    return np.array(Tlist), err


def _scan(T, y, w, tau, pairs):
    """Best broken line over every breakpoint pair (T1, T*) = (tau[i], tau[j])
    allowed by `pairs`, and over the two-segment lines (T1 = T*), by weighted
    least squares (w = bootstrap counts). Returns (T1, T*, a, c1, c2) of
    log err = a + c2 * max(T* - T, 0) + c1 * max(T1 - T, 0)."""
    X = np.maximum(tau[:, None] - T[None, :], 0.0)  # (n_tau, n_T)
    sw = w.sum()
    Xw = X * w
    sx = Xw.sum(axis=1)
    sy = w @ y
    sxy = Xw @ y - sx * sy / sw  # (n_tau,)
    sxx = Xw @ X.T - np.outer(sx, sx) / sw  # (n_tau, n_tau)
    syy = w @ y**2 - sy**2 / sw
    d = np.diag(sxx)

    # two segments (c1 = 0); a negative slope is not allowed (the line is then
    # flat), d = 0 if a bootstrap resample left no point before the breakpoint
    ok = (sxy > 0) & (d > 0)
    c2_two = np.where(ok, sxy / np.where(ok, d, 1.0), 0.0)
    rss_two = syy - c2_two * sxy
    j2 = np.argmin(rss_two)

    # three segments: 2x2 normal equations for (c1, c2), rows T1, columns T*
    s11, s22 = d[:, None], d[None, :]
    y1, y2 = sxy[:, None], sxy[None, :]
    det = s11 * s22 - sxx**2
    good = pairs & (det > 1e-12 * s11 * s22)
    det = np.where(good, det, 1.0)
    c1 = (s22 * y1 - sxx * y2) / det
    c2 = (s11 * y2 - sxx * y1) / det
    rss = np.where(good & (c1 >= 0) & (c2 >= 0), syy - c1 * y1 - c2 * y2, np.inf)
    i3, j3 = np.unravel_index(np.argmin(rss), rss.shape)

    if rss[i3, j3] < rss_two[j2]:
        i, j, c1, c2 = i3, j3, c1[i3, j3], c2[i3, j3]
    else:
        i, j, c1, c2 = j2, j2, 0.0, c2_two[j2]
    a = (sy - c1 * sx[i] - c2 * sx[j]) / sw
    return tau[i], tau[j], a, c1, c2


def fit_broken_line(T, err, n_boot=200, min_points=5, n_grid=801, seed=0):
    """Three-segment broken-line fit of log err(T) (see the module docstring).

    min_points : data points in each segment at least
    n_grid     : breakpoints tried (for T1 and for T*)
    n_boot     : bootstrap resamples for the uncertainty of T*

    Returns {"Tstar", "Tstar_err", "floor", "rate", "T1", "rate1", "T"}:
    floor = E_floor, rate = b (decay rate of the error just before T*),
    T1 and rate1 = b1 the end and the rate of the initial drop, T = the
    fitted T values."""
    T = np.asarray(T, dtype=float)
    y = np.log(np.asarray(err, dtype=float))
    if np.any(~np.isfinite(y)):
        raise ValueError("err must be positive and finite to be fitted in log scale")
    if len(T) < 3 * min_points:
        raise ValueError(f"too few T values ({len(T)}) for the broken-line fit")

    tau = np.linspace(T[min_points - 1], T[-min_points], n_grid)
    # at least min_points data points between T1 and T*
    n_below = np.searchsorted(T, tau, side="right")
    pairs = (n_below[None, :] - n_below[:, None]) >= min_points

    t1, tstar, a, c1, c2 = _scan(T, y, np.ones_like(T), tau, pairs)

    # bootstrap of the points: multinomial counts as weights
    rng = np.random.default_rng(seed)
    tstar_boot = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(len(T), np.full(len(T), 1.0 / len(T))).astype(float)
        tstar_boot[k] = _scan(T, y, w, tau, pairs)[1]

    return {
        "Tstar": tstar,
        "Tstar_err": tstar_boot.std(ddof=1),
        "floor": np.exp(a),
        "rate": c2,
        "T1": t1,
        "rate1": c1 + c2,
        "T": T,
    }


def broken_line(T, fit):
    """Fitted err(T) at the times T."""
    T = np.asarray(T, dtype=float)
    return fit["floor"] * np.exp(
        fit["rate"] * np.maximum(fit["Tstar"] - T, 0.0)
        + (fit["rate1"] - fit["rate"]) * np.maximum(fit["T1"] - T, 0.0)
    )


def load_fit(data):
    """The fit stored in a merged file (open npz or dict), None if it has none."""
    keys = [key for key in data.keys() if key.startswith(FIT_PREFIX)]
    if not keys:
        return None
    fit = {key[len(FIT_PREFIX) :]: data[key] for key in keys}
    return {k: (v.item() if np.ndim(v) == 0 else v) for k, v in fit.items()}


def fit_is_current(fit, Tlist):
    """True if `fit` is of the current model (FIT_KEYS) and was made with
    exactly the T values `Tlist` (False if T were added or removed
    afterwards, e.g. with APPEND=1 in merge_LZR.py)."""
    if any(key not in fit for key in FIT_KEYS):
        return False
    return np.array_equal(np.asarray(fit["T"], dtype=float), np.asarray(Tlist, dtype=float))


def current_fit(data, warn=True):
    """The stored fit of a merged file (open npz or dict) if it is there and
    matches the T values in the file; None otherwise (with a warning if it is
    stale and warn is True). What the error-vs-T plots use."""
    fit = load_fit(data)
    if fit is None:
        return None
    Tlist = [int(m.group(1)) for m in map(_T_ENERGY.match, data.keys()) if m]
    if not fit_is_current(fit, sorted(Tlist)):
        if warn:
            print("Aviso: el ajuste de T* guardado no corresponde a los T del archivo "
                  "o es de un modelo anterior (vuelve a ejecutar TStarvsN.py); no se dibuja")
        return None
    return fit


def save_fit(path, fit):
    """Store `fit` in the merged file `path` as the fit_* keys, replacing any
    earlier fit. The other arrays are copied as they are (no recompression);
    the write goes through a temporary file, so a crash leaves `path` intact.
    The file must not be open (np.load without closing) on Windows."""
    tmp = path + ".tmp"
    try:
        with zipfile.ZipFile(path) as zin, zipfile.ZipFile(
            tmp, "w", allowZip64=True
        ) as zout:
            for info in zin.infolist():
                if info.filename.startswith(FIT_PREFIX):
                    continue
                with zin.open(info) as src, zout.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
            for key, value in fit.items():
                with zout.open(f"{FIT_PREFIX}{key}.npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, np.asarray(value), allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        # e.g. PermissionError on Windows if another process has `path` open
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def drop_fit(data):
    """Remove the fit_* keys from a dict of merged arrays (in place) and say
    so: for the scripts that rewrite a merged file with other data, after
    which the stored fit would be stale."""
    stale = [key for key in data if key.startswith(FIT_PREFIX)]
    for key in stale:
        del data[key]
    if stale:
        print("Aviso: se descarta el ajuste de T* guardado (vuelve a ejecutar TStarvsN.py)")


def plot_fit(ax, fit, color="black"):
    """Draw the fitted broken line and T* (dotted line, +-1 sigma band) on an
    error-vs-T axis."""
    Tfine = np.linspace(np.min(fit["T"]), np.max(fit["T"]), 1000)
    ax.plot(
        Tfine,
        broken_line(Tfine, fit),
        "--",
        color=color,
        linewidth=1.2,
        label=rf"Fit: $E_{{floor}}$ = {fit['floor']:.2g}, rate = {fit['rate']:.3g}",
    )
    ax.axvline(
        fit["Tstar"],
        color=color,
        linestyle=":",
        linewidth=1.2,
        label=rf"$T^*$ = {fit['Tstar']:.0f} $\pm$ {fit['Tstar_err']:.0f}",
    )
    ax.axvspan(
        fit["Tstar"] - fit["Tstar_err"],
        fit["Tstar"] + fit["Tstar_err"],
        color=color,
        alpha=0.1,
        linewidth=0,
    )

"""
T* against N: the annealing time from which the final energy error of the
LZR schedule stops decreasing, from a three-segment broken-line fit of
log err(T) (src/tstar_fit.py), with its bootstrap uncertainty as error bars.
The fit of each N is stored in its merged file (fit_* keys), where the
error-vs-T plots of QuantumResourcesvsT.py, QuantumResourcesComparation.py
and FinalEnergyvsQuantumResources.py pick it up; it is redone only if it is
missing, stale (the T values of the file changed, or it is of an older fit
model) or REFIT is True.
Input: merged QuantumResourcesvsT_N={N}_LZR{tag}.npz for every N in Nlist
(missing N are skipped). Set tag, tag_T, Nlist at the top.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from src.tstar_fit import current_fit, final_energy_errors, fit_broken_line, save_fit

tag = "_FF_bounded"  # "_FF", "_bounded", ... any merged LZR run
tag_T = ""  # "_more_T" or ""
Nlist = range(5, 16, 2)
REFIT = False  # True: redo the fit even if the stored one is current

path = "../../images/FrustatedRing/QuantumResourcesvsT/TStarvsN/"
os.makedirs(path, exist_ok=True)

Ns, Tstar, Tstar_err = [], [], []
for N in Nlist:
    archivo = (
        f"../../generated/FrustatedRing/QuantumResourcesvsT/"
        f"QuantumResourcesvsT_N={N}_LZR{tag}{tag_T}.npz"
    )
    if not os.path.exists(archivo):
        print(f"N={N}: no existe {archivo}, se omite")
        continue

    with np.load(archivo) as data:
        # a stale fit is simply redone here, no warning needed
        fit = None if REFIT else current_fit(data, warn=False)
        if fit is None:
            Tlist, err = final_energy_errors(data)
    # the file must be closed before it is rewritten
    if fit is None:
        fit = fit_broken_line(Tlist, err)
        save_fit(archivo, fit)
        print(f"N={N}: ajuste guardado en {archivo}")

    print(
        f"N={N}: T* = {fit['Tstar']:.1f} +- {fit['Tstar_err']:.1f}, "
        f"E_floor = {fit['floor']:.3g}, rate = {fit['rate']:.4g} "
        f"(initial drop up to T1 = {fit['T1']:.1f}, rate {fit['rate1']:.3g})"
    )
    Ns.append(N)
    Tstar.append(fit["Tstar"])
    Tstar_err.append(fit["Tstar_err"])

if not Ns:
    raise RuntimeError(f"No hay ningún archivo LZR{tag}{tag_T} para N en {list(Nlist)}")

plt.figure(figsize=(7, 5))
plt.errorbar(Ns, Tstar, yerr=Tstar_err, fmt="o-", linewidth=1, markersize=5, capsize=3)
plt.xticks(Ns)
plt.xlabel("N")
plt.ylabel(r"$T^*$ (stabilization of the final energy error)")
plt.title(f"LZR{tag + tag_T}")
plt.grid()

filename = f"{path}TStar_LZR{tag}{tag_T}.png"
plt.savefig(filename, dpi=200, bbox_inches="tight")
print(f"Guardado: {filename}")
plt.show()

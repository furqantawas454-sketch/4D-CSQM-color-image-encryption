# Each of the four Lyapunov exponents (LE1..LE4) versus each control parameter (a, b, c, d): 4x4 grid
import numpy as np
from common import *
OUT = "out/"; names = ["a","b","c","d"]; var = ["x","y","z","w"]; NV = 600
vals = np.linspace(0.1, 100, NV)
import os
if os.path.exists(OUT+"le_grid.npy"): L = np.load(OUT+"le_grid.npy")
else:
    L = np.zeros((4, NV, 4))
    for c in range(4):
        for i, v in enumerate(vals):
            p = DEFAULT_P.copy(); p[c] = v
            L[c, i] = csqm_lyapunov(p, 3000)
    np.save(OUT+"le_grid.npy", L)
cols = [C2, C3, C1, C4]
fig, axs = plt.subplots(4, 4, figsize=(W2, 6.6), sharex="col")
for k in range(4):
    lo = min(0, L[:, :, k].min()) - 0.2; hi = L[:, :, k].max() + 0.3
    for c in range(4):
        ax = axs[k, c]; y = L[c, :, k]
        ax.plot(vals, y, color=cols[k], lw=0.8)
        ax.fill_between(vals, 0, y, where=y > 0, color=cols[k], alpha=0.15, lw=0)
        ax.axhline(0, color="k", lw=0.6, ls="--"); ax.set_ylim(lo, hi); ax.tick_params(labelsize=7)
        ax.set_title(f"({'abcdefghijklmnop'[k*4+c]}) $\\lambda_{var[k]}$ vs ${names[c]}$", fontsize=8.5)
        ax.text(0.97, 0.06, f"min = {y.min():.3f}", transform=ax.transAxes, ha="right", fontsize=6.5,
                bbox=dict(fc="w", ec="0.7", lw=0.4, boxstyle="round,pad=0.2"))
        if c == 0: ax.set_ylabel(f"$\\lambda_{var[k]}$")
        if k == 3: ax.set_xlabel(f"${names[c]}$")
fig.tight_layout(h_pad=0.5, w_pad=0.4)
fig.savefig(OUT+"fig_le_grid.pdf"); fig.savefig(OUT+"fig_le_grid.png"); plt.close(fig)
print([[round(float(L[c,:,k].min()),4) for c in range(4)] for k in range(4)])

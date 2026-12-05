# Bifurcation diagrams of all four state variables (x, y, z, w) versus each parameter (a, b, c, d),
# and the full Lyapunov spectrum versus each parameter
import numpy as np
from common import *
OUT = "out/"; names = ["a","b","c","d"]; var = ["x","y","z","w"]; NV = 600
vals = np.linspace(0.1, 100, NV)
cols = [C1, C2, C3, C4]
fig, axs = plt.subplots(4, 4, figsize=(W2, 6.6), sharex="col", sharey=True)
L = np.zeros((4, NV, 4))
for c in range(4):
    BX = []; BY = [[], [], [], []]
    for i, v in enumerate(vals):
        p = DEFAULT_P.copy(); p[c] = v
        o = csqm_orbit(DEFAULT_S, p, 150, 500)
        BX += [v]*150
        for k in range(4): BY[k] += list(o[:, k])
        L[c, i] = csqm_lyapunov(p, 3000)
    for k in range(4):
        ax = axs[k, c]
        ax.scatter(BX, BY[k], s=0.05, color=cols[k], alpha=0.5, lw=0, rasterized=True)
        ax.set_ylim(0, 1); ax.tick_params(labelsize=7)
        ax.set_title(f"({'abcdefghijklmnop'[k*4+c]}) ${var[k]}$ vs ${names[c]}$", fontsize=8.5)
        if c == 0: ax.set_ylabel(f"${var[k]}$")
        if k == 3: ax.set_xlabel(f"${names[c]}$")
fig.tight_layout(h_pad=0.5, w_pad=0.4)
fig.savefig(OUT+"fig_bif_all.pdf"); fig.savefig(OUT+"fig_bif_all.png"); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(W2, 2.2), sharey=True)
for c in range(4):
    for k, col in enumerate([C2, C3, C1, C4]):
        axs[c].plot(vals, L[c, :, k], color=col, lw=0.7, label=f"LE$_{k+1}$")
    axs[c].axhline(0, color="k", lw=0.6, ls="--")
    axs[c].set_xlabel(f"${names[c]}$"); axs[c].set_title(f"({'abcd'[c]}) LEs vs ${names[c]}$", fontsize=8.5)
    axs[c].tick_params(labelsize=7)
axs[0].set_ylabel("Lyapunov exponents"); axs[0].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(w_pad=0.4)
fig.savefig(OUT+"fig_le_params.pdf"); fig.savefig(OUT+"fig_le_params.png"); plt.close(fig)
print("min LE4 per param:", [float(L[c,:,3].min()) for c in range(4)])

# Smallest Lyapunov exponent lambda_w on three parameter planes
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from common import *
OUT = "out/"; names = ["a","b","c","d"]
@njit(parallel=True, cache=True)
def le_grid(i1, i2, g1, g2):
    M = np.zeros((len(g2), len(g1)))
    for r in prange(len(g2)):
        for q in range(len(g1)):
            p = DEFAULT_P.copy(); p[i1] = g1[q]; p[i2] = g2[r]
            M[r, q] = csqm_lyapunov(p, 1500)[3]
    return M
g = np.linspace(0.1, 100, 120)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4))
for k, (i1, i2) in enumerate([(0,1), (1,2), (2,3)]):
    M = le_grid(i1, i2, g, g)
    im = axs[k].pcolormesh(g, g, M, cmap="inferno", shading="auto", rasterized=True)
    axs[k].contour(g, g, M, levels=[0], colors="w", linewidths=0.7, linestyles="--")
    axs[k].set_xlabel(f"${names[i1]}$"); axs[k].set_ylabel(f"${names[i2]}$")
    axs[k].set_title(f"({'abc'[k]}) $\\lambda_w$ on (${names[i1]}$, ${names[i2]}$)")
    cb = fig.colorbar(im, ax=axs[k], fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(OUT+"fig_le_planes.pdf"); fig.savefig(OUT+"fig_le_planes.png"); plt.close(fig)
print("ok")

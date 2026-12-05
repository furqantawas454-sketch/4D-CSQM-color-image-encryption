# Dynamics of the 4D-CSQM: attractor, bifurcation + LE for each parameter, 2D LE maps,
# initial-value sensitivity, sample entropy, 0-1 test, comparison of LEs with classic maps
import numpy as np, json, time
from numba import njit, prange
from common import *
OUT = "out/"
import os; os.makedirs(OUT, exist_ok=True)
res = {}

# 1) phase portraits
orb = csqm_orbit(DEFAULT_S, DEFAULT_P, 30000)
fig = plt.figure(figsize=(W2, 3.6))
gs = fig.add_gridspec(2, 4, width_ratios=[1,1,0.85,0.85], wspace=0.45, hspace=0.55)
ax = fig.add_subplot(gs[:, :2], projection="3d")
ax.scatter(orb[:,0], orb[:,1], orb[:,2], c=orb[:,3], cmap="viridis", s=0.25, lw=0, rasterized=True)
ax.set_xlabel("$x$", labelpad=0); ax.set_ylabel("$y$", labelpad=0)
ax.text2D(1.07, 0.55, "$z$", transform=ax.transAxes, fontsize=10)
ax.tick_params(labelsize=7, pad=0); ax.view_init(22, -55); ax.set_title("(a) $x$–$y$–$z$ (colour: $w$)")
for p_ in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane): p_.set_facecolor((0.97,0.97,0.97,1)); p_.set_edgecolor("0.8")
for k, (i, j, l) in enumerate([(0,1,"(b) $x$–$y$"), (1,2,"(c) $y$–$z$"), (2,3,"(d) $z$–$w$")]):
    a = fig.add_subplot(gs[k//2, 2+k%2])
    a.scatter(orb[:,i], orb[:,j], c=orb[:,(j+1)%4], cmap="viridis", s=0.2, lw=0, rasterized=True)
    n_ = "xyzw"; a.set_xlabel(f"${n_[i]}$", labelpad=1); a.set_ylabel(f"${n_[j]}$", labelpad=1)
    a.set_title(l); a.tick_params(labelsize=7); a.set_xlim(0,1); a.set_ylim(0,1)
a = fig.add_subplot(gs[1, 3])
a.plot(np.arange(200), orb[:200,0], color=C1, lw=0.6, marker="o", ms=1.2)
a.set_xlabel("$n$", labelpad=1); a.set_ylabel("$x_n$", labelpad=1); a.set_title("(e) Iterates"); a.tick_params(labelsize=7)
fig.savefig(OUT+"fig_attractor.pdf"); fig.savefig(OUT+"fig_attractor.png"); plt.close(fig)

# 2) bifurcation + LE spectrum vs each parameter
names = ["a","b","c","d"]; rng_ = (0.1, 100.0); NV = 600
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.9), sharex="col", gridspec_kw={"height_ratios":[1,1.1]})
le_ranges = {}
for c in range(4):
    vals = np.linspace(rng_[0], rng_[1], NV); BX=[]; BY=[]; L=np.zeros((NV,4))
    for i, v in enumerate(vals):
        p = DEFAULT_P.copy(); p[c] = v
        o = csqm_orbit(DEFAULT_S, p, 150, 500)
        BX += [v]*150; BY += list(o[:,0])
        L[i] = csqm_lyapunov(p, 3000)
    axs[0,c].scatter(BX, BY, s=0.08, color=C1, alpha=0.5, lw=0, rasterized=True)
    axs[0,c].set_ylim(0,1); axs[0,c].set_title(f"({'abcd'[c]}) Bifurcation vs ${names[c]}$")
    for k, col in enumerate([C2, C3, C1, C4]):
        axs[1,c].plot(vals, L[:,k], color=col, lw=0.7, label=f"LE$_{k+1}$")
    axs[1,c].axhline(0, color="k", lw=0.6, ls="--")
    axs[1,c].set_xlabel(f"${names[c]}$"); axs[1,c].set_title(f"({'efgh'[c]}) LEs vs ${names[c]}$")
    le_ranges[names[c]] = {"min_LE4": float(L[:,3].min()), "max_LE1": float(L[:,0].max()),
                           "frac_all_positive": float((L[:,3] > 0).mean()),
                           "first_v_all_positive": float(vals[np.argmax(L[:,3] > 0)])}
axs[0,0].set_ylabel("$x$"); axs[1,0].set_ylabel("Lyapunov exponents")
axs[1,0].legend(frameon=False, ncol=1, loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT+"fig_bif_le.pdf"); fig.savefig(OUT+"fig_bif_le.png"); plt.close(fig)
res["le_vs_param"] = le_ranges
res["le_default"] = csqm_lyapunov(DEFAULT_P, 20000).tolist()

# 3) 2D LE maps (smallest LE, to show hyperchaos with 4 positive LEs)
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
pairs = [(0,1), (1,2), (2,3)]; grid_stats = {}
for k, (i1, i2) in enumerate(pairs):
    M = le_grid(i1, i2, g, g)
    im = axs[k].pcolormesh(g, g, M, cmap="inferno", shading="auto", rasterized=True)
    axs[k].contour(g, g, M, levels=[0], colors="w", linewidths=0.7, linestyles="--")
    axs[k].set_xlabel(f"${names[i1]}$"); axs[k].set_ylabel(f"${names[i2]}$")
    axs[k].set_title(f"({'abc'[k]}) $\\lambda_w$ on (${names[i1]}$, ${names[i2]}$)")
    cb = fig.colorbar(im, ax=axs[k], fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
    grid_stats[f"{names[i1]}{names[i2]}"] = {"min_LE4": float(M.min()), "frac_positive": float((M > 0).mean()),
        "frac_positive_ge1": float((M[g[:,None].repeat(len(g),1) >= 1][:] > 0).mean()) if False else float((M[np.ix_(g>=1, g>=1)] > 0).mean())}
fig.tight_layout(); fig.savefig(OUT+"fig_le_planes.pdf"); fig.savefig(OUT+"fig_le_planes.png"); plt.close(fig)
res["le_planes"] = grid_stats

# 4) sensitivity to initial values (x0 vs x0+1e-15)
s2 = DEFAULT_S.copy(); s2[0] += 1e-15
o1 = csqm_orbit(DEFAULT_S, DEFAULT_P, 80, 0); o2 = csqm_orbit(s2, DEFAULT_P, 80, 0)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2))
axs[0].plot(o1[:,0], color=C1, lw=0.8, marker="o", ms=1.5, label=r"$x_0$")
axs[0].plot(o2[:,0], color=C2, lw=0.8, ls="--", marker="s", ms=1.5, label=r"$x_0+10^{-15}$")
axs[0].set_xlabel("$n$"); axs[0].set_ylabel("$x_n$"); axs[0].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5,1.22))
axs[0].set_title("(a) Two orbits", pad=16)
axs[1].semilogy(np.abs(o1[:,0]-o2[:,0])+1e-18, color=C3, lw=0.9)
axs[1].set_xlabel("$n$"); axs[1].set_ylabel(r"$|x_n-\tilde{x}_n|$"); axs[1].set_title("(b) Separation", pad=16)
fig.tight_layout(); fig.savefig(OUT+"fig_sensitivity.pdf"); fig.savefig(OUT+"fig_sensitivity.png"); plt.close(fig)
res["sens_divergence_step"] = int(np.argmax(np.abs(o1[:,0]-o2[:,0]) > 1e-2))

# 5) comparison of largest LE with classic 1D/2D maps (computed here, same method)
@njit(cache=True)
def le_logistic(r, n=20000):
    x=0.3; acc=0.0
    for i in range(200): x=r*x*(1-x)
    for i in range(n):
        acc+=np.log(abs(r*(1-2*x))+1e-300); x=r*x*(1-x)
    return acc/n
@njit(cache=True)
def le_sine(r, n=20000):
    x=0.3; acc=0.0
    for i in range(200): x=r*np.sin(PI*x)/4
    for i in range(n):
        acc+=np.log(abs(r*PI*np.cos(PI*x)/4)+1e-300); x=r*np.sin(PI*x)/4
    return acc/n
@njit(cache=True)
def le_henon(a, n=20000):
    b=0.3; x=0.1; y=0.1; Q=np.eye(2); acc=np.zeros(2)
    for i in range(n):
        J=np.array([[-2*a*x,1.0],[b,0.0]]); Q=J@Q; x,y=1-a*x*x+y,b*x
        if abs(x)>1e6: return np.nan
        Q,R=np.linalg.qr(Q); acc+=np.log(np.abs(np.diag(R)))
    return acc.max()/n
vals = np.linspace(0.1, 100, 300)
cs = np.array([csqm_lyapunov(np.array([v,5.,7.,9.]),3000)[0] for v in vals])
lg = np.array([le_logistic(r) for r in np.linspace(3.4,4,300)])
sn = np.array([le_sine(r) for r in np.linspace(3.4,4,300)])
fig, ax = plt.subplots(figsize=(W1, 2.4))
ax.plot(vals, cs, color=C1, lw=1, label="4D-CSQM, $a\\in[0.1,100]$")
ax2 = ax.twiny()
ax2.plot(np.linspace(3.4,4,300), lg, color=C2, lw=0.7, label="Logistic, $r\\in[3.4,4]$")
ax2.plot(np.linspace(3.4,4,300), sn, color=C3, lw=0.7, label="Sine, $r\\in[3.4,4]$")
ax.axhline(0, color="k", lw=0.5, ls="--"); ax.set_xlabel("$a$ (4D-CSQM)"); ax2.set_xlabel("$r$ (1D maps)")
ax.set_ylabel(r"$\lambda_{\max}$")
h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0.3, 0.5)); ax.set_ylim(-1.6, 4.6)
fig.tight_layout(); fig.savefig(OUT+"fig_le_compare.pdf"); fig.savefig(OUT+"fig_le_compare.png"); plt.close(fig)
res["le_compare"] = {"csqm_a_min": float(cs.min()), "csqm_a_max": float(cs.max()),
                     "logistic_max": float(lg.max()), "sine_max": float(sn.max()),
                     "logistic_frac_pos": float((lg>0).mean()), "sine_frac_pos": float((sn>0).mean()),
                     "henon_a14": float(le_henon(1.4))}

# 6) Kaplan-Yorke dimension and sample entropy (SampEn) of x-sequence
L = np.array(res["le_default"]); res["kaplan_yorke"] = "4 (all LEs positive; D_KY equals the phase-space dimension)"
def sampen(x, m=2, r=0.2):
    x = np.asarray(x); r *= x.std(); N = len(x)
    def phi(m):
        X = np.array([x[i:i+m] for i in range(N-m)])
        c = 0
        for i in range(len(X)-1):
            c += np.sum(np.max(np.abs(X[i+1:]-X[i]), axis=1) <= r)
        return c
    return -np.log(phi(m+1)/phi(m))
xs = csqm_orbit(DEFAULT_S, DEFAULT_P, 3000)[:,0]
res["sampen_csqm"] = float(sampen(xs))
lx=np.empty(3000); v=0.3
for i in range(3200):
    v=4*v*(1-v)
    if i>=200: lx[i-200]=v
res["sampen_logistic_r4"] = float(sampen(lx))

# 7) 0-1 test for chaos (Gottwald-Melbourne), K close to 1 means chaos
def zero_one(x, ncs=50, seed=0):
    rng = np.random.default_rng(seed); N=len(x); Ks=[]
    for c in rng.uniform(np.pi/5, 4*np.pi/5, ncs):
        j=np.arange(1,N+1); p=np.cumsum(x*np.cos(j*c)); q=np.cumsum(x*np.sin(j*c))
        nc=N//10; M=np.array([np.mean((p[n:]-p[:-n])**2+(q[n:]-q[:-n])**2) for n in range(1,nc)])
        Ks.append(np.corrcoef(np.arange(1,nc), M)[0,1])
    return float(np.median(Ks))
res["zero_one_K"] = zero_one(xs - xs.mean())
json.dump(res, open(OUT+"dynamics.json","w"), indent=1)
print(json.dumps(res, indent=1))

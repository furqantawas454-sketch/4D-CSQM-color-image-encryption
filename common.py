# Common settings: the proposed 4D cyclic sine-quadratic map (4D-CSQM) and plot style
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit
PI = np.pi
DEFAULT_P = np.array([3.0, 5.0, 7.0, 9.0])      # (a, b, c, d)
DEFAULT_S = np.array([0.1, 0.2, 0.3, 0.4])      # (x0, y0, z0, w0)

plt.rcParams.update({
 "font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],"mathtext.fontset":"stix",
 "font.size":9,"axes.labelsize":10,"axes.titlesize":10,"legend.fontsize":8,
 "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
 "axes.linewidth":0.8,"savefig.dpi":600,"savefig.bbox":"tight","figure.dpi":150})
C1, C2, C3, C4 = "#0072B2", "#D55E00", "#009E73", "#CC79A7"   # Okabe-Ito
W2 = 7.16   # double-column width (inches)
W1 = 3.5    # single-column width

@njit(cache=True)
def csqm_step(s, p):
    x, y, z, w = s[0], s[1], s[2], s[3]
    a, b, c, d = p[0], p[1], p[2], p[3]
    out = np.empty(4)
    out[0] = (a*np.sin(PI*y) + b*w*w + x) % 1.0
    out[1] = (b*np.sin(PI*z) + c*x*x + y) % 1.0
    out[2] = (c*np.sin(PI*w) + d*y*y + z) % 1.0
    out[3] = (d*np.sin(PI*x) + a*z*z + w) % 1.0
    return out

@njit(cache=True)
def csqm_jac(s, p):
    x, y, z, w = s[0], s[1], s[2], s[3]
    a, b, c, d = p[0], p[1], p[2], p[3]
    J = np.eye(4)
    J[0,1] = a*PI*np.cos(PI*y); J[0,3] = 2*b*w
    J[1,2] = b*PI*np.cos(PI*z); J[1,0] = 2*c*x
    J[2,3] = c*PI*np.cos(PI*w); J[2,1] = 2*d*y
    J[3,0] = d*PI*np.cos(PI*x); J[3,2] = 2*a*z
    return J

@njit(cache=True)
def csqm_orbit(s0, p, n, skip=1000):
    s = s0.copy()
    for i in range(skip): s = csqm_step(s, p)
    out = np.empty((n, 4))
    for i in range(n):
        s = csqm_step(s, p); out[i] = s
    return out

@njit(cache=True)
def csqm_lyapunov(p, n=4000, s0=DEFAULT_S):
    """Full Lyapunov spectrum by the QR (Benettin) method."""
    s = s0.copy()
    for i in range(500): s = csqm_step(s, p)
    Q = np.eye(4); acc = np.zeros(4)
    for i in range(n):
        Q = np.ascontiguousarray(csqm_jac(s, p)) @ np.ascontiguousarray(Q)
        s = csqm_step(s, p)
        Q, R = np.linalg.qr(Q)
        acc += np.log(np.abs(np.diag(R)))
    return np.sort(acc/n)[::-1]

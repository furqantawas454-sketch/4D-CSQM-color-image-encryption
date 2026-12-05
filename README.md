# 4D-CSQM colour image encryption

Code for the paper **"A four-dimensional cyclic sine–quadratic hyperchaotic map with wide-range chaos and its use in joint-channel colour image encryption"** (Furqan Ahmad).

The code builds the proposed 4D cyclic sine–quadratic map (4D-CSQM), studies its dynamics, and implements and tests the colour image cipher. Every figure and table in the paper can be reproduced with the scripts below, run in numbered order.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.5, numba 0.68, scipy 1.18, matplotlib 3.11, Pillow 13, scikit-image 0.26.

## Quick check (about 1 minute)

```bash
python 00_quick_check.py
```

This script encrypts and decrypts Peppers ($512\times512$). It checks that decryption is lossless and prints the entropy, the adjacent-pixel correlation and one NPCR/UACI value. Expected output (the time depends on the machine):

```
Lossless decryption : True
Encryption time     : 0.1620 s
Cipher entropy      : 7.9998
Corr. horizontal R  : -0.0041
Corr. horizontal G  : +0.0023
Corr. horizontal B  : +0.0027
NPCR / UACI (%)     : 99.6142 / 33.4432
```

## Full reproduction

```bash
./run_all.sh
```

Or run the scripts one by one in this order. Later scripts read results saved by earlier ones in `out/`.

| Step | Script | What it does | Paper |
|---|---|---|---|
| – | `common.py` | The 4D-CSQM map, its Jacobian, Lyapunov exponents (QR method), plot style | (module) |
| – | `cipher.py` | The cipher: keyed SHA-256 salt, key schedule, global cross-channel permutation, two-pass S-box diffusion, decryption | (module) |
| 0 | `00_quick_check.py` | Encrypt/decrypt check on Peppers | – |
| 1 | `01_dynamics.py` | Phase portraits, sensitivity to $x_0$, comparison with logistic and sine maps, complexity measures; saves `out/dynamics.json` | Fig. 1, 5, 6; Table 1 |
| 2 | `02_bifurcation_all.py` | Bifurcation diagrams of $x, y, z, w$ versus $a, b, c, d$ (4×4) | Fig. 2 |
| 3 | `03_lyapunov_grid.py` | Lyapunov exponents $\lambda_x \dots \lambda_w$ versus $a, b, c, d$ (4×4) | Fig. 3 |
| 4 | `04_lyapunov_planes.py` | $\lambda_w$ on the parameter planes $(a,b)$, $(b,c)$, $(c,d)$ | Fig. 4 |
| 5 | `05_security.py` | Encryption of all test images, key space, key sensitivity, entropy, local entropy, chi-square, correlations, NPCR/UACI, special images, speed; saves `out/security.json` and `out/ciphers.npz` | Tables 2–12, 15, 17 |
| 6 | `06_robustness.py` | Salt-and-pepper noise, Gaussian noise and cropping attacks | Table 16 |
| 7 | `07_figures.py` | Encryption results, histograms, key sensitivity, special images, robustness figures | Fig. 8–10, 12, 13 |
| 8 | `08_scatter_3d.py` | 3D adjacent-pixel scatter plots (replaces the 2D version made in step 7) | Fig. 11 |
| 9 | `09_sbox_eval.py` | S-box nonlinearity, SAC, BIC, LP and DP for the Peppers S-box and over 1000 random keys; saves `out/sbox.json` | Tables 13, 14 |
| 10 | `10_tables.py` | Writes all LaTeX tables and numbers from the saved JSON results to `paper/` | Tables 1–12, 15–18 |

Steps 1 to 5 are the slow ones. With numba they take from a few minutes up to about an hour each on a normal laptop. Steps 1 and 2 also make some extra figures that are not in the final paper (`fig_bif_le`, `fig_le_params`).

## Secret key

The default key is in `cipher.py`:

- initial values $(x_0, y_0, z_0, w_0)$
- parameters $(a, b, c, d) = (3, 5, 7, 9)$

The salt $s = \mathrm{SHA256}(K \,\|\, H\|W\|3 \,\|\, P)$ is computed from the key and the image. It is stored with the cipher image and is needed for decryption.

## Test images

The `imgs/` folder holds the colour test images used in the paper:

- Peppers, Baboon, Airplane and Fruits at $256\times256$ and $512\times512$, from the USC-SIPI image database
- Kodak image 23 at its original size and at $1024\times1024$, for the speed test

They are included only so the results can be reproduced. Their copyright stays with their owners.

## Comparison values

Values for other schemes in the comparison tables are copied from the cited papers. They are not computed by this code.

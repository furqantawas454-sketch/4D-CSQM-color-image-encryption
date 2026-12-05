#!/usr/bin/env bash
# Runs every script in order. Results go to out/ (data and figures) and paper/ (LaTeX tables).
set -e
for s in 00_quick_check.py 01_dynamics.py 02_bifurcation_all.py 03_lyapunov_grid.py 04_lyapunov_planes.py \
         05_security.py 06_robustness.py 07_figures.py 08_scatter_3d.py 09_sbox_eval.py 10_tables.py; do
  echo "=== $s"; python3 "$s"
done

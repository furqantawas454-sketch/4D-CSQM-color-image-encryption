# Builds LaTeX tables and number macros from the JSON results
import json, numpy as np
from scipy.stats import norm
R = json.load(open("out/security.json")); D = json.load(open("out/dynamics.json"))
T = "paper/tables/"; import os; os.makedirs(T, exist_ok=True)
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]
f4 = lambda x: f"{x:.4f}"; f5 = lambda x: f"{x:.5f}"
def w(name, s): open(T+name+".tex", "w").write(s)
def tab(cap, lab, cols, body, note=None, size="\\footnotesize"):
    s = "\\begin{table}[!htbp]\n\\centering\n"+size+"\n\\caption{"+cap+"}\\label{"+lab+"}\n\\begin{tabular}{"+cols+"}\n\\toprule\n"+body+"\\bottomrule\n\\end{tabular}\n"
    if note: s += "\\par\\vspace{2pt}\\parbox{0.95\\linewidth}{\\scriptsize "+note+"}\n"
    return s+"\\end{table}\n"

def crit(MN, al, F=255):
    n = (F - norm.ppf(1-al)*np.sqrt(F/MN))/(F+1)*100
    mu = (F+2)/(3*F+3)*100; sg = np.sqrt((F+2)*(F*F+2*F+3)/(18*(F+1)**2*MN*F))*100; q = norm.ppf(1-al/2)
    return n, mu-q*sg, mu+q*sg
CR = {s: {al: crit(s*s, al) for al in (0.05, 0.01, 0.001)} for s in (256, 512)}

# --- Table: Lyapunov exponents comparison
le = D["le_default"]
body = "System & Dim. & Lyapunov exponents & No. positive & Hyperchaotic range \\\\\n\\midrule\n"
body += "Zhou et al. \\cite{zhou2025} (5D, cont.) & 5 & 1.4002, 0.8084, 0.6665, $-$0.1335, $-$10.5936 & 3 & specific parameter set \\\\\n"
body += "Panwar et al. \\cite{panwar2024} (6D, cont.) & 6 & 1.4620, 0.1433, 0.0725, 0.0449, 0, $-$12.0700 & 4 & specific parameter set \\\\\n"
body += "Sun and Wu \\cite{sunwu2025} (3D map) & 3 & 14.4300, 12.4506, 3.1006 & 3 & selected parameter sets \\\\\n"
body += "Zhang et al. \\cite{zhangH2025} (2D-ELSCM) & 2 & LE$_{\\max}$ = 8.3175 & 2 & $a,b\\in[1,100]$ \\\\\n"
body += f"Logistic map ($r$=4, computed) & 1 & {D['le_compare']['logistic_max']:.4f} & 1 & $r\\in[3.57,4]$ with windows \\\\\n"
body += f"\\textbf{{4D-CSQM (this work)}} & 4 & \\textbf{{{le[0]:.4f}, {le[1]:.4f}, {le[2]:.4f}, {le[3]:.4f}}} & \\textbf{{4}} & \\textbf{{each of $a,b,c,d\\in[0.1,100]$}} \\\\\n"
w("t_le", tab("Lyapunov exponent comparison.", "tab:le", "lllcl", body, size="\\scriptsize"))

# --- Table: key space
body = "Scheme & Key space \\\\\n\\midrule\n"
for s, v in [("Panwar et al. \\cite{panwar2024}", "$2^{128}$"), ("Tao et al. \\cite{tao2025}", "$2^{192}$"), ("Zhou et al. \\cite{zhou2025}", "$2^{256}$"),
             ("Sun and Wu \\cite{sunwu2025}", "$\\approx 2^{309}$"), ("Wang et al. \\cite{wang2026}", "$2^{384}$"), ("{\\.I}nce et al. \\cite{ince2024}", "$2^{800}$"),
             ("Alexan et al. \\cite{alexan2025}", "$2^{52822}$")]:
    body += f"{s} & {v} \\\\\n"
body += "\\textbf{Proposed} & $\\mathbf{10^{120}\\approx 2^{398}}$ (+ 256-bit keyed salt) \\\\\n"
w("t_keyspace", tab("Key space comparison.", "tab:keyspace", "ll", body,
  note="Very large values reported by some works count every stored parameter at full precision; they are not directly comparable with a key space bounded by the precision of the chaotic state."))

# --- Table: key sensitivity
ks = R["key_sensitivity"]; body = "Changed key & $\\Delta$ & \\multicolumn{2}{c}{Encryption ($C$ vs $C'$)} & \\multicolumn{2}{c}{Decryption with wrong key} \\\\\n & & NPCR (\\%) & UACI (\\%) & NPCR (\\%) & UACI (\\%) \\\\\n\\midrule\n"
for k, v in ks.items():
    kk = {"x0":"$x_0$","y0":"$y_0$","z0":"$z_0$","w0":"$w_0$"}.get(k, f"${k}$")
    body += f"{kk} & $10^{{{int(np.log10(v['delta']))}}}$ & {f4(v['enc_npcr'])} & {f4(v['enc_uaci'])} & {f4(v['dec_npcr'])} & {f4(v['dec_uaci'])} \\\\\n"
body += "\\midrule\nZhou et al. \\cite{zhou2025} (one-bit change) & -- & -- & -- & 99.60--99.61 & 31.6--34.05 \\\\\n"
w("t_keysens", tab("Key sensitivity comparison.", "tab:keysens", "lcrrrr", body,
  note="For decryption the reference is the plain image, so UACI depends on the image content and is not expected to equal 33.46\\%. Values of Zhou et al.\\ are from their key sensitivity table."))

# --- Table: global entropy
body = "Image & Size & R & G & B & Average \\\\\n\\midrule\n"
for s in (256, 512):
    for n in NAMES:
        e = R[f"{n}_{s}"]["cipher"]["entropy"]; body += f"{n} & {s} & {f4(e[0])} & {f4(e[1])} & {f4(e[2])} & {f4(np.mean(e))} \\\\\n"
body += "\\midrule\n"
body += "Peppers, Zhou et al. \\cite{zhou2025} & 512 & 7.9993 & 7.9994 & 7.9992 & 7.9993 \\\\\nBaboon, Zhou et al. \\cite{zhou2025} & 512 & 7.9993 & 7.9994 & 7.9992 & 7.9993 \\\\\n"
body += "Airplane, Zhou et al. \\cite{zhou2025} & 512 & 7.9993 & 7.9992 & 7.9994 & 7.9993 \\\\\nPeppers, Alexan et al. \\cite{alexan2025} & 256 & -- & -- & -- & 7.99878 \\\\\n"
body += "Sun and Wu \\cite{sunwu2025} & -- & 7.9993 & 7.9993 & 7.9993 & 7.9993 \\\\\nPanwar et al. \\cite{panwar2024} (avg.) & 256 & -- & -- & -- & 7.9992 \\\\\n"
body += "{\\.I}nce et al. \\cite{ince2024} (avg.) & -- & -- & -- & -- & 7.9993 \\\\\nTao et al. \\cite{tao2025} (avg.) & -- & -- & -- & -- & 7.9994 \\\\\nWang et al. \\cite{wang2026} (avg.) & -- & -- & -- & -- & 7.9982 \\\\\n"
w("t_entropy", tab("Entropy of cipher images.", "tab:entropy", "lcrrrr", body))

# --- Table: plain entropy
body = "Image & R & G & B \\\\\n\\midrule\n"
for n in NAMES:
    e = R[f"{n}_512"]["plain"]["entropy"]; body += f"{n} & {f4(e[0])} & {f4(e[1])} & {f4(e[2])} \\\\\n"
w("t_plainentropy", tab("Entropy of plain images.", "tab:plainentropy", "lrrr", body))

# --- Table: local entropy
mc = R["local_entropy_mc"]; body = "Image & Size & R & G & B & Pass ($\\alpha$=0.05) \\\\\n\\midrule\n"
lo, hi = mc["lo_0.05"], mc["hi_0.05"]
for s in (256, 512):
    for n in NAMES:
        e = R[f"{n}_{s}"]["cipher"]["local_entropy"]
        ok = all(lo <= x <= hi for x in e)
        body += f"{n} & {s} & {f5(e[0])} & {f5(e[1])} & {f5(e[2])} & {'Yes' if ok else 'No'} \\\\\n"
w("t_localentropy", tab("Local Shannon entropy of cipher images.", "tab:localentropy", "lcrrrc", body,
  note=f"$k=30$, $T_B=1936$; acceptance interval for $\\alpha=0.05$: [{lo:.5f}, {hi:.5f}]. "
       "The acceptance interval was obtained from 3000 Monte-Carlo trials on truly random blocks (Section~\\ref{sec:local}). None of the compared works in Table~\\ref{tab:entropy} reports local entropy for colour images, so no external comparison is given."))

# --- Table: chi-square
c05 = R["chi2_crit_0.05"]; c01 = R["chi2_crit_0.01"]
mk = lambda v: f"{v:.2f}" if v < c05 else (f"{v:.2f}$^{{\\dagger}}$" if v < c01 else f"{v:.2f}$^{{\\ddagger}}$")
body = "Image & Size & R & G & B \\\\\n\\midrule\n"
for s in (256, 512):
    for n in NAMES:
        x = R[f"{n}_{s}"]["cipher"]["chi2"]; body += f"{n} & {s} & " + " & ".join(mk(v) for v in x) + " \\\\\n"
for nm in ("black", "white"):
    x = R["special"][nm]["chi2"]; body += f"All-{nm} & 512 & " + " & ".join(mk(v) for v in x) + " \\\\\n"
w("t_chi2", tab("Chi-square test of cipher histograms.", "tab:chi2", "lcrrr", body,
  note=f"Critical values: $\\chi^2_{{0.05}}(255)={c05:.2f}$, $\\chi^2_{{0.01}}(255)={c01:.2f}$. "
       "$^{\\dagger}$ Above the 5\\% critical value but below the 1\\% value. $^{\\ddagger}$ Above the 1\\% critical value. With 30 independent channel tests, about 1.5 values above the 5\\% threshold and 0.3 above the 1\\% threshold are expected even for a perfect random source. None of the compared works reports chi-square values for colour cipher images."))

# --- Table: correlation (ours, all images, 512)
body = "Image & Dir. & \\multicolumn{3}{c}{Plain image} & \\multicolumn{3}{c}{Cipher image} \\\\\n & & R & G & B & R & G & B \\\\\n\\midrule\n"
for n in NAMES:
    r = R[f"{n}_512"]
    for d in "HVD":
        body += (f"{n} & {d} & " if d == "H" else f" & {d} & ") + " & ".join(f4(r["plain"]["corr"][c][d]) for c in range(3)) + " & " + " & ".join(f5(r["cipher"]["corr"][c][d]) for c in range(3)) + " \\\\\n"
    if n != NAMES[-1]: body += "\\midrule\n"
w("t_corr", tab("Adjacent-pixel correlation coefficients.", "tab:corr", "llrrrrrr", body, size="\\scriptsize"))

# --- Table: correlation comparison (Peppers)
pr = R["Peppers_512"]["cipher"]["corr"]
body = "Scheme & H & V & D \\\\\n\\midrule\n"
body += "Zhou et al. \\cite{zhou2025} (R/G/B, 512) & 0.0010/$-$0.0001/$-$0.0012 & $-$0.0013/$-$0.0009/0.0007 & 0.0020/0.0012/$-$0.0008 \\\\\n"
body += "Alexan et al. \\cite{alexan2025} (256) & $-$0.00329 & 0.00031 & $-$0.00567 \\\\\n"
body += "Sun and Wu \\cite{sunwu2025} (R/G/B) & 0.0007/$-$0.005/0.0005 & $-$0.009/$-$0.0025/0.0010 & 0.0028/$-$0.0031/0.0010 \\\\\n"
body += "Panwar et al. \\cite{panwar2024} (avg., 256) & 0.0020 & 0.0004 & 0.0013 \\\\\n"
body += "\\textbf{Proposed} (R/G/B, 512) & " + " & ".join("/".join(f"{pr[c][d]:.4f}".replace("-", "$-$") for c in range(3)) for d in "HVD") + " \\\\\n"
w("t_corrcmp", tab("Correlation comparison for Peppers.", "tab:corrcmp", "llll", body, size="\\scriptsize",
  note="Sun and Wu report one set of values without naming the image; Panwar et al.\\ report averages over their colour images."))

# --- Table: cross channel
body = "Image & \\multicolumn{3}{c}{Plain} & \\multicolumn{3}{c}{Cipher} \\\\\n & R--G & R--B & G--B & R--G & R--B & G--B \\\\\n\\midrule\n"
for n in NAMES:
    a = R[f"{n}_512"]["plain"]["cross_channel"]; b = R[f"{n}_512"]["cipher"]["cross_channel"]
    body += f"{n} & " + " & ".join(f4(a[k]) for k in ("RG","RB","GB")) + " & " + " & ".join(f5(b[k]) for k in ("RG","RB","GB")) + " \\\\\n"
w("t_cross", tab("Cross-channel correlation.", "tab:cross", "lrrrrrr", body))

# --- Table: NPCR/UACI ours
body = "Image & Size & NPCR mean & NPCR min & UACI mean & UACI range & Pass \\\\\n\\midrule\n"
for s in (256, 512):
    n05, u05l, u05h = CR[s][0.05]
    for n in NAMES:
        r = R[f"{n}_{s}"]; ok = r["npcr"]["mean"] > n05 and u05l < r["uaci"]["mean"] < u05h
        body += f"{n} & {s} & {f4(r['npcr']['mean'])} & {f4(r['npcr']['min'])} & {f4(r['uaci']['mean'])} & {r['uaci']['min']:.2f}--{r['uaci']['max']:.2f} & {'Yes' if ok else 'No'} \\\\\n"
cap = (f"NPCR and UACI (\\%) over 100 one-pixel changes. Critical values ($\\alpha=0.05$): $256\\times256$: $\\mathcal{{N}}^*={CR[256][0.05][0]:.4f}$, "
       f"$\\mathcal{{U}}^*\\in[{CR[256][0.05][1]:.4f},{CR[256][0.05][2]:.4f}]$; $512\\times512$: $\\mathcal{{N}}^*={CR[512][0.05][0]:.4f}$, $\\mathcal{{U}}^*\\in[{CR[512][0.05][1]:.4f},{CR[512][0.05][2]:.4f}]$.")
w("t_npcr", tab("NPCR and UACI (\\%) over 100 one-pixel changes.", "tab:npcr", "lcrrrcc", body, note=cap.split("changes. ")[1] + " Pass: the mean NPCR over the 100 trials is above $\\mathcal{N}^*$ and the mean UACI is inside the acceptance interval."))

# --- Table: NPCR/UACI comparison
body = "Scheme & Image (size) & NPCR (\\%) & UACI (\\%) \\\\\n\\midrule\n"
for s, i, n_, u in [("Zhou et al. \\cite{zhou2025}", "Peppers (512)", "99.6202", "33.4739"), ("Zhou et al. \\cite{zhou2025}", "Baboon (512)", "99.6159", "33.3971"),
                    ("Zhou et al. \\cite{zhou2025}", "Airplane (512)", "99.6151", "33.4495"), ("Alexan et al. \\cite{alexan2025}", "Peppers (256)", "99.6068", "32.0919"),
                    ("Panwar et al. \\cite{panwar2024}", "colour avg. (256)", "99.5956", "33.4061"), ("Zhang et al. \\cite{zhangH2025}", "average", "99.6090", "33.4707"),
                    ("{\\.I}nce et al. \\cite{ince2024}", "14 colour images, avg.", "99.6122", "33.4690"), ("Tao et al. \\cite{tao2025}", "average", "99.6172", "33.4646"),
                    ("Sun and Wu \\cite{sunwu2025}", "--", "96.61", "33.46")]:
    body += f"{s} & {i} & {n_} & {u} \\\\\n"
for n, s in (("Peppers", 512), ("Baboon", 512), ("Airplane", 512), ("Peppers", 256)):
    r = R[f"{n}_{s}"]; body += f"\\textbf{{Proposed}} & {n} ({s}) & \\textbf{{{f4(r['npcr']['mean'])}}} & \\textbf{{{f4(r['uaci']['mean'])}}} \\\\\n"
w("t_npcrcmp", tab("NPCR and UACI comparison.", "tab:npcrcmp", "llrr", body,
  note="Values are copied as printed in each paper. The NPCR of Sun and Wu is reported as 96.61\\%."))

# --- Table: robustness
rob = R["robustness"]; body = "Attack & Level & PSNR (dB) & SSIM \\\\\n\\midrule\n"
for k, a, l in [("sp_0.001","Salt \\& pepper","0.1\\%"),("sp_0.005","Salt \\& pepper","0.5\\%"),("sp_0.01","Salt \\& pepper","1\\%"),("sp_0.05","Salt \\& pepper","5\\%"),
                ("crop_1_16","Cropping","1/16"),("crop_1_4","Cropping","1/4"),("crop_1_2","Cropping","1/2"),
                ("gauss_0.0001","Gaussian","$\\sigma^2=10^{-4}$"),("gauss_0.001","Gaussian","$\\sigma^2=10^{-3}$")]:
    body += f"{a} & {l} & {rob[k]['psnr']:.2f} & {rob[k]['ssim']:.4f} \\\\\n"
w("t_robust", tab("Decryption quality under noise and cropping.", "tab:robust", "llrr", body,
  note="Gaussian noise changes almost every cipher pixel, and the non-linear S-box turns each change into a random error; this limitation is discussed in Section~\\ref{sec:discussion}. The compared works show noise results only as images or report them for other settings, so no numeric comparison is given."))

# --- Table: speed
sp = R["speed"]; body = "Scheme & Platform & $256\\times256$ & $512\\times512$ \\\\\n\\midrule\n"
body += "Zhou et al. \\cite{zhou2025} & MATLAB, R9-7940HX 2.4 GHz & 0.7711 & 3.0342 \\\\\n"
body += "Alexan et al. \\cite{alexan2025} & Mathematica, Core i7 & 0.1602 & 0.4851 \\\\\n"
body += f"\\textbf{{Proposed}} & Python/Numba, Xeon 2.1 GHz & \\textbf{{{sp['256x256']['enc_s']:.4f}}} & \\textbf{{{sp['512x512']['enc_s']:.4f}}} \\\\\n"
w("t_speedcmp", tab("Encryption time comparison (s).", "tab:speedcmp", "llrr", body,
  note="Times come from different software and hardware and are given only as a rough guide. {\\.I}nce et al.\\ \\cite{ince2024} report an average of 29~ms without a per-size breakdown."))
body = "Size & Encryption (s) & Decryption (s) & Throughput (MB/s) \\\\\n\\midrule\n"
for k, v in sp.items(): body += f"${k.replace('x','\\times')}\\times3$ & {v['enc_s']:.4f} & {v['dec_s']:.4f} & {v['MBps']:.2f} \\\\\n"
w("t_speed", tab("Encryption and decryption time.", "tab:speed", "lrrr", body))

# --- Table: special images
body = "Image & Entropy (R/G/B) & Corr. H (R/G/B) & Corr. V (R/G/B) & Corr. D (R/G/B) \\\\\n\\midrule\n"
for nm in ("black", "white"):
    s_ = R["special"][nm]
    body += f"All-{nm} & " + "/".join(f"{x:.4f}" for x in s_["entropy"]) + " & " + " & ".join("/".join(f"{s_['corr'][c][d]:.4f}".replace("-", "$-$") for c in range(3)) for d in "HVD") + " \\\\\n"
w("t_special", tab("Cipher statistics of special images.", "tab:special", "lllll", body, size="\\scriptsize"))

# --- numbers for the text
m = {}
m["LEa"], m["LEb"], m["LEc"], m["LEd"] = [f"{x:.4f}" for x in le]
m["LEminFour"] = f"{min(v['min_LE4'] for v in D['le_vs_param'].values()):.4f}"
m["SampEn"] = f"{D['sampen_csqm']:.4f}"; m["SampEnLog"] = f"{D['sampen_logistic_r4']:.4f}"; m["ZeroOne"] = f"{D['zero_one_K']:.4f}"
m["DivStep"] = str(D["sens_divergence_step"])
m["PepNPCR"] = f4(R["Peppers_512"]["npcr"]["mean"]); m["PepUACI"] = f4(R["Peppers_512"]["uaci"]["mean"])
allN = [R[f"{n}_{s}"]["npcr"]["mean"] for n in NAMES for s in (256,512)]; allU = [R[f"{n}_{s}"]["uaci"]["mean"] for n in NAMES for s in (256,512)]
m["AvgNPCR"] = f4(np.mean(allN)); m["AvgUACI"] = f4(np.mean(allU))
fixmin = min(R[f"{n}_{s}"]["npcr_fixed_salt"]["min"] for n in NAMES for s in (256,512)); m["FixSaltMin"] = f4(fixmin)
fixmean = np.mean([R[f"{n}_{s}"]["npcr_fixed_salt"]["mean"] for n in NAMES for s in (256,512)]); m["FixSaltMean"] = f4(fixmean)
m["BlackOnePx"] = f4(R["special"]["black_1px_fixed_salt_npcr_uaci"][0])
ents = [np.mean(R[f"{n}_512"]["cipher"]["entropy"]) for n in NAMES]; m["AvgEnt"] = f4(np.mean(ents))
m["EncFive"] = f"{sp['512x512']['enc_s']:.4f}"; m["EncTwo"] = f"{sp['256x256']['enc_s']:.4f}"; m["EncTen"] = f"{sp['1024x1024']['enc_s']:.4f}"
m["MBps"] = f"{sp['512x512']['MBps']:.2f}"; m["SPone"] = f"{rob['sp_0.01']['psnr']:.2f}"; m["CropQuarter"] = f"{rob['crop_1_4']['psnr']:.2f}"
m["WrongSalt"] = f4(R["wrong_salt_dec_npcr"])
maxc = max(abs(R[f"{n}_512"]["cipher"]["corr"][c][d]) for n in NAMES for c in range(3) for d in "HVD"); m["MaxCorr"] = f"{maxc:.4f}"
m["NstarFive"] = f"{CR[512][0.05][0]:.4f}"
chis=[v for n in NAMES for s_ in (256,512) for v in R[f"{n}_{s_}"]["cipher"]["chi2"]]+[v for nm in ("black","white") for v in R["special"][nm]["chi2"]]
m["ChiN"]=str(len(chis)); m["ChiFailFive"]=str(sum(v>=c05 for v in chis)); m["ChiFailOne"]=str(sum(v>=c01 for v in chis))
les_=[x for n in NAMES for s_ in (256,512) for x in R[f"{n}_{s_}"]["cipher"]["local_entropy"]]
m["LocN"]=str(len(les_)); m["LocFail"]=str(sum(not(lo<=x<=hi) for x in les_))
open("paper/numbers.tex","w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
print(m)

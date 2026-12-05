# Full security and performance analysis of the proposed cipher (no NIST suite, by design)
import numpy as np, json, time, os, platform, subprocess
from PIL import Image
from scipy.stats import norm, chi2
from skimage.metrics import structural_similarity as ssim
from common import *
from cipher import encrypt, decrypt, KEY
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]
load = lambda n: np.array(Image.open(f"imgs/{n}.png").convert("RGB"))
R = {}

def npcr_uaci(a, b):
    a = a.astype(np.int16); b = b.astype(np.int16)
    return 100*np.mean(a != b), 100*np.mean(np.abs(a-b))/255

def critical(MN, F=255):
    out = {}
    for al in (0.05, 0.01, 0.001):
        n = (F - norm.ppf(al)*np.sqrt(F/MN)) / (F+1) * 100
        mu = (F+2)/(3*F+3)*100
        sg = np.sqrt((F+2)*(F*F+2*F+3)/(18*(F+1)**2*MN*F))*100
        q = norm.ppf(al/2)
        out[str(al)] = {"N": n, "U_lo": mu+q*sg, "U_hi": mu-q*sg}
    return out
R["npcr_uaci_critical"] = {"256": critical(256*256), "512": critical(512*512)}

def entropy(ch):
    h = np.bincount(ch.ravel(), minlength=256)/ch.size; h = h[h>0]
    return float(-(h*np.log2(h)).sum())

def local_entropy(ch, k=30, TB=1936, seed=0):
    """Mean Shannon entropy of k randomly chosen non-overlapping blocks of TB pixels (raster-order blocks)."""
    rng = np.random.default_rng(seed); v = ch.ravel(); nb = v.size // TB
    idx = rng.choice(nb, size=k, replace=False)
    return float(np.mean([entropy(v[i*TB:(i+1)*TB]) for i in idx]))

# Monte-Carlo acceptance interval of local entropy for truly random images (k=30, TB=1936)
rng = np.random.default_rng(12345)
mc = [np.mean([entropy(rng.integers(0,256,1936,dtype=np.uint8)) for _ in range(30)]) for _ in range(3000)]
R["local_entropy_mc"] = {"mean": float(np.mean(mc)), "lo_0.05": float(np.percentile(mc,2.5)), "hi_0.05": float(np.percentile(mc,97.5)),
                         "lo_0.001": float(np.percentile(mc,0.05)), "hi_0.001": float(np.percentile(mc,99.95))}

def corr_all(ch):
    ch = ch.astype(float)
    pairs = {"H": (ch[:, :-1], ch[:, 1:]), "V": (ch[:-1, :], ch[1:, :]), "D": (ch[:-1, :-1], ch[1:, 1:])}
    return {k: float(np.corrcoef(a.ravel(), b.ravel())[0,1]) for k, (a, b) in pairs.items()}

def chisq(ch):
    o = np.bincount(ch.ravel(), minlength=256); e = ch.size/256
    return float(((o-e)**2/e).sum())
R["chi2_crit_0.05"] = float(chi2.ppf(0.95, 255)); R["chi2_crit_0.01"] = float(chi2.ppf(0.99, 255))

cache = {}
for size in (256, 512):
    for n in NAMES:
        P = load(f"{n}_{size}"); C, salt = encrypt(P, KEY); D = decrypt(C, KEY, salt)
        assert (D == P).all()
        cache[(n, size)] = (P, C, salt)
        r = {"lossless": True}
        for tag, I in (("plain", P), ("cipher", C)):
            r[tag] = {"entropy": [entropy(I[...,c]) for c in range(3)],
                      "local_entropy": [local_entropy(I[...,c], seed=c) for c in range(3)],
                      "chi2": [chisq(I[...,c]) for c in range(3)],
                      "corr": [corr_all(I[...,c]) for c in range(3)],
                      "cross_channel": {"RG": float(np.corrcoef(I[...,0].ravel(), I[...,1].ravel())[0,1]),
                                        "RB": float(np.corrcoef(I[...,0].ravel(), I[...,2].ravel())[0,1]),
                                        "GB": float(np.corrcoef(I[...,1].ravel(), I[...,2].ravel())[0,1])}}
        # differential attack: change one random pixel value by +1 (mod 256), 100 trials
        rr = np.random.default_rng(7); NP=[]; UA=[]; NPfix=[]; UAfix=[]; per_ch=[]
        for t in range(100):
            P2 = P.copy(); i, j, c = rr.integers(0,size), rr.integers(0,size), rr.integers(0,3)
            P2[i,j,c] = (int(P2[i,j,c]) + 1) % 256
            C2, _ = encrypt(P2, KEY)
            a, b = npcr_uaci(C, C2); NP.append(a); UA.append(b)
            C3, _ = encrypt(P2, KEY, salt)          # same salt: tests the diffusion layer alone
            a, b = npcr_uaci(C, C3); NPfix.append(a); UAfix.append(b)
            per_ch.append([npcr_uaci(C[...,k], C3[...,k])[0] for k in range(3)])
        r["npcr"] = {"mean": float(np.mean(NP)), "min": float(np.min(NP)), "max": float(np.max(NP))}
        r["uaci"] = {"mean": float(np.mean(UA)), "min": float(np.min(UA)), "max": float(np.max(UA))}
        r["npcr_fixed_salt"] = {"mean": float(np.mean(NPfix)), "min": float(np.min(NPfix))}
        r["uaci_fixed_salt"] = {"mean": float(np.mean(UAfix)), "min": float(np.min(UAfix)), "max": float(np.max(UAfix))}
        r["npcr_per_channel_fixed_salt"] = np.mean(per_ch, axis=0).tolist()
        R[f"{n}_{size}"] = r
        print(n, size, "done", flush=True)

# key sensitivity (Peppers 512): perturb each key component, same salt
P, C, salt = cache[("Peppers", 512)]
ks = {}; names = ["x0","y0","z0","w0","a","b","c","d"]
for i, nm in enumerate(names):
    K2 = list(KEY); K2[i] += 1e-15 if i < 4 else 1e-13
    C2, _ = encrypt(P, tuple(K2), salt); D2 = decrypt(C, tuple(K2), salt)
    e = npcr_uaci(C, C2); d = npcr_uaci(P, D2)
    ks[nm] = {"delta": 1e-15 if i < 4 else 1e-13, "enc_npcr": e[0], "enc_uaci": e[1], "dec_npcr": d[0], "dec_uaci": d[1],
              "dec_entropy": float(np.mean([entropy(D2[...,c]) for c in range(3)]))}
    if nm == "x0": np.save(OUT+"ks_C2.npy", C2); np.save(OUT+"ks_D2.npy", D2)
R["key_sensitivity"] = ks
# wrong salt (one bit flipped) on decryption
s2 = salt.copy(); s2[0] ^= 1; Dw = decrypt(C, KEY, s2); R["wrong_salt_dec_npcr"] = npcr_uaci(P, Dw)[0]

# key space
R["key_space"] = {"bits_from_8_doubles_1e-15": float(8*np.log2(1e15)), "note": "4 initial values in (0,1) and 4 parameters, each with precision 1e-15; salt adds per-image randomness"}

# special images (chosen-plaintext style)
sp = {}
for nm, I in (("black", np.zeros((512,512,3), np.uint8)), ("white", np.full((512,512,3), 255, np.uint8))):
    Cs, ss = encrypt(I, KEY); assert (decrypt(Cs, KEY, ss) == I).all()
    sp[nm] = {"entropy": [entropy(Cs[...,c]) for c in range(3)], "chi2": [chisq(Cs[...,c]) for c in range(3)],
              "corr": [corr_all(Cs[...,c]) for c in range(3)]}
    np.save(OUT+f"special_{nm}.npy", Cs)
# two black images differing in one pixel (fixed salt): does diffusion still spread?
B1 = np.zeros((512,512,3), np.uint8); B2 = B1.copy(); B2[0,0,0] = 1
Cb1, sb = encrypt(B1, KEY); Cb2, _ = encrypt(B2, KEY, sb); sp["black_1px_fixed_salt_npcr_uaci"] = npcr_uaci(Cb1, Cb2)
R["special"] = sp

# robustness: noise and cropping on Peppers 512 cipher
def psnr(a, b):
    m = np.mean((a.astype(float)-b.astype(float))**2); return float(10*np.log10(255**2/m)) if m > 0 else float("inf")
rob = {}; rr = np.random.default_rng(3); outs = {}
for dens in (0.001, 0.005, 0.01, 0.05):
    Cn = C.copy(); m = rr.random(C.shape[:2]) < dens; Cn[m] = np.where(rr.random((m.sum(),1)) < 0.5, 0, 255)
    D = decrypt(Cn, KEY, salt); rob[f"sp_{dens}"] = {"psnr": psnr(P, D), "ssim": float(ssim(P, D, channel_axis=2))}; outs[f"sp_{dens}"] = D
for var in (0.0001, 0.0005, 0.001):
    Cn = np.clip(C/255 + rr.normal(0, np.sqrt(var), C.shape), 0, 1); Cn = np.round(Cn*255).astype(np.uint8)
    D = decrypt(Cn, KEY, salt); rob[f"gauss_{var}"] = {"psnr": psnr(P, D), "ssim": float(ssim(P, D, channel_axis=2))}; outs[f"gauss_{var}"] = D
for nm, sl in (("crop_1_16", (slice(0,128), slice(0,128))), ("crop_1_4", (slice(128,384), slice(128,384))), ("crop_1_2", (slice(0,512), slice(0,256)))):
    Cn = C.copy(); Cn[sl] = 0; D = decrypt(Cn, KEY, salt)
    rob[nm] = {"psnr": psnr(P, D), "ssim": float(ssim(P, D, channel_axis=2))}; outs[nm] = D; outs[nm+"_cipher"] = Cn
R["robustness"] = rob
np.savez_compressed(OUT+"robust_outputs.npz", **outs)

# speed
sp = {}
for nm, I in (("256x256", load("Peppers_256")), ("512x512", load("Peppers_512")), ("768x512", load("Kodim23_768x512")), ("1024x1024", load("Kodim23_1024"))):
    encrypt(I, KEY); Ts=[]; Td=[]
    for _ in range(10):
        t0=time.perf_counter(); Cx, sx = encrypt(I, KEY); t1=time.perf_counter(); decrypt(Cx, KEY, sx); t2=time.perf_counter()
        Ts.append(t1-t0); Td.append(t2-t1)
    sp[nm] = {"enc_s": float(np.mean(Ts)), "dec_s": float(np.mean(Td)), "MBps": float(I.size/np.mean(Ts)/2**20)}
cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()
R["speed"] = sp; R["platform"] = {"cpu": cpu, "python": platform.python_version(), "numpy": np.__version__}
json.dump(R, open(OUT+"security.json","w"), indent=1)
np.savez_compressed(OUT+"ciphers.npz", **{f"{n}_{s}_C": cache[(n,s)][1] for (n,s) in cache}, **{f"{n}_{s}_salt": cache[(n,s)][2] for (n,s) in cache})
print("ALL DONE")

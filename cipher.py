# Proposed colour image cipher: keyed-salt key schedule, 4D-CSQM keystreams,
# global cross-channel permutation, S-box based bidirectional cross-channel diffusion
import numpy as np, hashlib, struct
from numba import njit
from common import csqm_step

def key_bytes(key):
    return struct.pack("<8d", *key)

def make_salt(img, key):
    """256-bit keyed salt: SHA-256(secret key || image size || image bytes). Sent with the cipher image."""
    h = hashlib.sha256(); h.update(key_bytes(key)); h.update(struct.pack("<3I", *img.shape)); h.update(img.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8).copy()

def effective_state(key, salt):
    t = np.array([int.from_bytes(salt[4*i:4*i+4].tobytes(), "little") / 2**32 for i in range(8)])
    s0 = (np.array(key[:4]) + 0.5*t[:4]) % 1.0
    s0[s0 == 0] = 0.5
    p = np.array(key[4:]) + t[4:]
    return s0, p

@njit(cache=True)
def keystream(s0, p, L, skip=1000):
    """Returns 3L chaotic values in [0,1): used for permutation, forward and backward diffusion."""
    s = s0.copy()
    for i in range(skip): s = csqm_step(s, p)
    n = 3*L + 256
    out = np.empty(n + 4)
    k = 0
    while k < n:
        s = csqm_step(s, p)
        for j in range(4):
            out[k+j] = s[j]
        k += 4
    return out[:n]

def schedule(key, salt, L):
    s0, p = effective_state(key, salt)
    ks = keystream(s0, p, L)
    perm = np.argsort(ks[:L], kind="stable")
    k1 = (np.floor(ks[L:2*L] * 1e14) % 256).astype(np.uint8)
    k2 = (np.floor(ks[2*L:3*L] * 1e14) % 256).astype(np.uint8)
    sbox = np.argsort(ks[3*L:3*L+256], kind="stable").astype(np.uint8)
    inv = np.empty(256, np.uint8); inv[sbox] = np.arange(256, dtype=np.uint8)
    return perm, k1, k2, sbox, inv

@njit(cache=True)
def diffuse(v, k1, k2, S, iv):
    """Two-pass diffusion. Each output depends on the current input, the two previous outputs
    (16-bit feedback state) and a keystream byte; a non-linear S-box is applied in each step."""
    L = v.size
    c = np.empty(L, np.uint8); d = np.empty(L, np.uint8)
    p1, p2 = np.int64(iv[0]), np.int64(iv[1])          # c_{i-1}, c_{i-2}
    for i in range(L):                                   # forward pass
        c[i] = S[(np.int64(v[i]) + p1 + k1[i]) & 255] ^ p2
        p2 = p1; p1 = np.int64(c[i])
    n1, n2 = np.int64(iv[2]), np.int64(iv[3])          # d_{i+1}, d_{i+2}
    for i in range(L-1, -1, -1):                         # backward pass
        d[i] = S[(np.int64(c[i]) + n1 + k2[i]) & 255] ^ n2
        n2 = n1; n1 = np.int64(d[i])
    return d

@njit(cache=True)
def undiffuse(d, k1, k2, Si, iv):
    L = d.size
    c = np.empty(L, np.uint8); v = np.empty(L, np.uint8)
    for i in range(L):
        n1 = np.int64(iv[2]) if i == L-1 else np.int64(d[i+1])
        n2 = np.int64(iv[3]) if i >= L-2 else np.int64(d[i+2])
        if i == L-2: n2 = np.int64(iv[2])
        c[i] = (np.int64(Si[np.int64(d[i]) ^ n2]) - n1 - k2[i]) & 255
    for i in range(L):
        p1 = np.int64(iv[0]) if i == 0 else np.int64(c[i-1])
        p2 = np.int64(iv[1]) if i <= 1 else np.int64(c[i-2])
        if i == 1: p2 = np.int64(iv[0])
        v[i] = (np.int64(Si[np.int64(c[i]) ^ p2]) - p1 - k1[i]) & 255
    return v

def encrypt(img, key, salt=None):
    """img: uint8 array H x W x 3. Returns (cipher image, salt)."""
    if salt is None: salt = make_salt(img, key)
    L = img.size
    perm, k1, k2, S, Si = schedule(key, salt, L)
    v = img.reshape(-1)[perm]                # global scrambling across R, G and B together
    d = diffuse(v, k1, k2, S, salt[28:32].astype(np.int64))
    return d.reshape(img.shape), salt

def decrypt(cimg, key, salt):
    L = cimg.size
    perm, k1, k2, S, Si = schedule(key, salt, L)
    v = undiffuse(cimg.reshape(-1), k1, k2, Si, salt[28:32].astype(np.int64))
    out = np.empty(L, np.uint8); out[perm] = v
    return out.reshape(cimg.shape)

KEY = (0.123456789012345, 0.234567890123456, 0.345678901234567, 0.456789012345678,
       13.579246801357, 24.680135792468, 35.791357924680, 46.802468013579)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    im = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    c, s = encrypt(im, KEY); assert (decrypt(c, KEY, s) == im).all(); print("round trip ok")

"""Cross-modal alignment study.

Question: are the frozen image (ViT) and audio (AST) spaces linearly related,
nonlinearly related, or unrelated? This sets the baseline the EqProp core must
beat.

Protocol:
  - mean-centre per modality using TRAIN statistics (anisotropy removal),
    then L2-normalise. Centring is essential: raw cosines are dominated by a
    shared cone (~0.66 image / ~0.87 audio) rather than content.
  - fit every alignment on TRAIN speakers only; evaluate on the
    speaker-disjoint TEST split.
  - association is label-mediated (no instance pairs exist), so pairs are
    formed by matching an image to a random same-digit audio clip.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/home/nakul/projects/associative-learning/src")

from pathlib import Path

import numpy as np

E = Path("/home/nakul/projects/associative-learning/data/embeddings")
L = lambda n: np.load(E / f"{n}.npz", allow_pickle=False)  # noqa: E731

itr, ite = L("image_train"), L("image_test")
atr, ate = L("audio_train"), L("audio_test")

RNG = np.random.default_rng(0)
CHANCE = 0.1


def prep(train_x, test_x):
    """Centre with train mean, then L2-normalise."""
    mu = train_x.mean(axis=0, keepdims=True)
    a = train_x - mu
    b = test_x - mu
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return a, b


Xi, Xt = prep(itr["embeddings"].astype(np.float64), ite["embeddings"].astype(np.float64))
Ya, Yt = prep(atr["embeddings"].astype(np.float64), ate["embeddings"].astype(np.float64))
yi, yt_i = itr["label"], ite["label"]
ya, yt_a = atr["label"], ate["label"]


def centroids(X, y, k=10):
    C = np.stack([X[y == d].mean(axis=0) for d in range(k)])
    return C / np.linalg.norm(C, axis=1, keepdims=True)


def retrieval(Xte, C):
    """Nearest-centroid accuracy in a shared space."""
    return float((Xte @ C.T).argmax(1).eq(np.arange(10)[Xte @ C.T == (Xte @ C.T).max(1, keepdims=True)]).mean()) if False else float(
        (Xte @ C.T).argmax(1) == (np.arange(10)[None, :] @ np.zeros((10, 1)) + 0)
    ) if False else float((Xte @ C.T).argmax(1).astype(int).__eq__(0)) if False else None


def acc(Xte, C, yte):
    pred = (Xte @ C.T).argmax(1)
    return float((pred == yte).mean())


print("=" * 66)
print("CROSS-MODAL ALIGNMENT STUDY")
print("=" * 66)
print(f"train: {Xi.shape} images / {Ya.shape} audio | test: {Xt.shape} / {Yt.shape}")
print(f"chance = {CHANCE:.2f}\n")

# ---------------------------------------------------------------- 1. RSA
print("[1] RSA — do the two modalities agree on how digits relate?")
Ci, Ca = centroids(Xi, yi), centroids(Ya, ya)
Ci_t, Ca_t = centroids(Xt, yt_i), centroids(Yt, yt_a)


def rdm(C):
    """1 - cosine similarity, upper triangle."""
    S = C @ C.T
    iu = np.triu_indices(len(C), 1)
    return (1.0 - S)[iu]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb)))


for nm, (A, B) in [("train", (Ci, Ca)), ("test", (Ci_t, Ca_t))]:
    r = spearman(rdm(A), rdm(B))
    # permutation test: shuffle digit labels of the audio RDM
    perm = []
    for _ in range(2000):
        p = RNG.permutation(10)
        perm.append(spearman(rdm(A), rdm(B[p])))
    perm = np.array(perm)
    pval = float((np.abs(perm) >= abs(r)).mean())
    print(f"  {nm:5}  RSA r={r:+.3f}  permutation p={pval:.3f}")

# ---------------------------------------------------------------- 2. CKA
print("\n[2] Linear CKA — do the representations encode the same thing?")
print("    (rotation/scale invariant; 1.0 = identical up to rotation)")


def cka(X, Y):
    n = min(len(X), len(Y))
    x = X[:n] - X[:n].mean(0, keepdims=True)
    y = Y[:n] - Y[:n].mean(0, keepdims=True)
    xty = np.linalg.norm(x.T @ y, "fro") ** 2
    xtx = np.linalg.norm(x.T @ x, "fro")
    yty = np.linalg.norm(y.T @ y, "fro")
    return float(xty / (xtx * yty))


# CKA needs corresponding samples; pair by digit (label-mediated)
def paired(X, yx, Y, yy, n):
    out_x, out_y = [], []
    for _ in range(n):
        d = RNG.integers(10)
        i = RNG.choice(np.where(yx == d)[0])
        j = RNG.choice(np.where(yy == d)[0])
        out_x.append(X[i]); out_y.append(Y[j])
    return np.array(out_x), np.array(out_y)


px, py = paired(Xi, yi, Ya, ya, 4000)
print(f"  cross-modal CKA (paired)      = {cka(px, py):.4f}")
print(f"  within-image CKA (self)       = {cka(px, px):.4f}   [reference: 1.0]")
ix1, ix2 = Xi[RNG.choice(len(Xi), 4000)], Xi[RNG.choice(len(Xi), 4000)]
print(f"  image-vs-random-image CKA     = {cka(ix1, ix2):.4f}   [~0 = unrelated]")

# ---------------------------------------------------------------- 3. Procrustes
print("\n[3] Procrustes — best orthogonal map fitted on many pairs")
px_te, py_te = paired(Xt, yt_i, Yt, yt_a, 3000)
px_tr, py_tr = paired(Xi, yi, Ya, ya, 20000)


def procrustes(X, Y):
    U, _, Vt = np.linalg.svd(X.T @ Y)
    return U @ Vt


R = procrustes(px_tr, py_tr)
Ca_norm = centroids(Ya, ya)
print(f"  img->aud orthogonal, test acc = {acc(Xt @ R, Ca_norm, yt_i):.3f}")
R2 = procrustes(py_tr, px_tr)
Ci_norm = centroids(Xi, yi)
print(f"  aud->img orthogonal, test acc = {acc(Yt @ R2, Ci_norm, yt_a):.3f}")

# ---------------------------------------------------------------- 4. Ridge
print("\n[4] Trained linear map (ridge), fitted on 20k label-matched pairs")


def ridge(X, Y, lam=1.0):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)


W = ridge(px_tr, py_tr, lam=10.0)
print(f"  img->aud ridge, test acc      = {acc(Xt @ W, Ca_norm, yt_i):.3f}")
W2 = ridge(py_tr, px_tr, lam=10.0)
print(f"  aud->img ridge, test acc      = {acc(Yt @ W2, Ci_norm, yt_a):.3f}")

# low-rank variant via PCA projection
print("\n[5] Low-rank linear map (PCA to k dims, then ridge)")
for k in (10, 32, 128):
    Ui, Si, Vti = np.linalg.svd(px_tr - px_tr.mean(0), full_matrices=False)
    Ua, Sa, Vta = np.linalg.svd(py_tr - py_tr.mean(0), full_matrices=False)
    Pi, Pa = Vti[:k].T, Vta[:k].T
    Wk = ridge(px_tr @ Pi, py_tr @ Pa, lam=1.0)
    Ck = centroids(Ya @ Pa, ya)
    print(f"  k={k:3d}  img->aud test acc        = {acc(Xt @ Pi @ Wk, Ck, yt_i):.3f}")

# ---------------------------------------------------------------- 6. MLP
print("\n[6] Nonlinear shallow MLP (bounds what a small nonlinear net achieves)")
try:
    import torch
    import torch.nn as nn

    from associative_learning import encoders

    dev = encoders.resolve_device()
    Xtr_t = torch.tensor(px_tr, dtype=torch.float32)
    Ytr_t = torch.tensor(py_tr, dtype=torch.float32)
    Xte_t = torch.tensor(Xt, dtype=torch.float32, device=dev)
    C_t = torch.tensor(Ca_norm, dtype=torch.float32, device=dev)
    yte_t = torch.tensor(yt_i, dtype=torch.long, device=dev)

    net = nn.Sequential(
        nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 768)
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    Xtr_t, Ytr_t = Xtr_t.to(dev), Ytr_t.to(dev)
    for step in range(3000):
        idx = torch.randint(0, len(Xtr_t), (512,), device=dev)
        loss = nn.functional.mse_loss(net(Xtr_t[idx]), Ytr_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = (net(Xte_t) @ C_t.T).argmax(1)
        print(f"  img->aud MLP, test acc        = {float((pred == yte_t).float().mean()):.3f}")
except Exception as e:
    print(f"  MLP skipped: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- reference
print("\n[ref] Within-modality ceilings (same protocol, same code)")
print(f"  image->image test acc         = {acc(Xt, centroids(Xi, yi), yt_i):.3f}")
print(f"  audio->audio test acc         = {acc(Yt, centroids(Ya, ya), yt_a):.3f}")
print("\nNote: 'no map' cross-modal is chance (0.100) — see TODO.md.")

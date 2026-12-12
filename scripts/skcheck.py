#!/usr/bin/env python3
"""scripts/skcheck.py: the reference for `megadv skcheck`: dinovol_2's teacher targets (loss/dino_clstoken_loss.py sinkhorn_knopp_teacher and
softmax_center_teacher, loss/ibot_patch_loss.py sinkhorn_knopp_teacher over the masked rows) transcribed to numpy, on the
whole batch (one process: world size 1, what R replicas all-reducing their sums compute). Prints the sums megadv skcheck
prints times R (it prints each replica's sum's mean over the replicas)."""
import numpy as np

N, K = 16, 40
M = (1 << 64) - 1


def xs(r):
    r ^= (r << 13) & M
    r ^= r >> 7
    r ^= (r << 17) & M
    return r


def s64(v):   # (int64_t) of a uint64 shifted right by 40: always non-negative
    return v


r = 7
t = np.zeros(N * K, np.float32)
s = np.zeros(N * K, np.float32)
for i in range(N * K):
    r = xs(r); a = (r >> 40) % 2000
    r = xs(r); b = (r >> 40) % 2000
    t[i] = np.float32(np.float32(a) / np.float32(400.0)) - np.float32(2.5)
    s[i] = np.float32(np.float32(b) / np.float32(500.0)) - np.float32(2.0)
t = t.reshape(N, K).astype(np.float64); s = s.reshape(N, K).astype(np.float64)
w = np.array([0.0 if i % 3 == 2 else 0.25 + 0.125 * (i % 4) for i in range(N)])
ct = np.array([0.1 * (k % 5) - 0.2 for k in range(K)], np.float32).astype(np.float64)
temp = 1 / np.float64(np.float32(1 / 0.05))


def sinkhorn_knopp_teacher(teacher_output, teacher_temp, B=None, n_iterations=3):   # dinovol_2, world size 1
    Q = np.exp(teacher_output / teacher_temp).T
    B = Q.shape[1] if B is None else B
    Kp = Q.shape[0]
    Q = Q / Q.sum()
    for _ in range(n_iterations):
        Q = Q / Q.sum(axis=1, keepdims=True) / Kp
        Q = Q / Q.sum(axis=0, keepdims=True) / B
    return (Q * B).T


def lsm(x):
    x = x / 0.1
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


l0 = (sinkhorn_knopp_teacher(t, temp) * lsm(s)).sum()
m = w > 0
l1 = ((sinkhorn_knopp_teacher(t[m], temp, B=int(m.sum())) * lsm(s[m])).sum(axis=1) * w[m]).sum()
l2 = (softmax((t - ct) / temp) * lsm(s)).sum()
bc = t.mean(axis=0).sum()
print(f"reference (dinovol_2, whole batch): sinkhorn {l0:.7g} weighted {l1:.7g} centered {l2:.7g} batch-center-sum {bc:.7g}")

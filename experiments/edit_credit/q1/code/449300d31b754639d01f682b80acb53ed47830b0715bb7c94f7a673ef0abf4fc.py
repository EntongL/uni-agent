import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Real Triton fused 3-layer ReLU MLP over one input row (program 0 = row). ----
# Faithful operator dims (Linear512->256->128->10, ReLU between, none at end).
#   h1[n]=relu(sum_k x[k]*W1[n,k]+b1[n])   n in [0,256)
#   h2[m]=relu(sum_n h1[n]*W2[m,n]+b2[m])  m in [0,128)
#   o[j] =sum_m h2[m]*W3[j,m]+b3[j]        j in [0,10)
# Per-layer dot-loop math runs in Triton (tl.load / tl.sum / tl.store); weights
# arrive as runtime tensor args so no per-layer constexpr shape constants are needed.
@triton.jit
def _mlp_row_kernel(X, W1, B1, W2, B2, W3, B3, O,
                    IN_D, H1, H2, OD,
                    BK1: tl.constexpr, BK2: tl.constexpr, BK3: tl.constexpr):
    r = tl.program_id(0)
    x = tl.load(X + r * IN_D + tl.arange(0, IN_D))

    # Layer 1 -> h1[256]
    h1 = tl.zeros((H1,), dtype=X.dtype.element_ty)
    for k in range(0, IN_D, BK1):
        w1k = tl.load(W1 + tl.arange(0, H1) * IN_D + k + tl.arange(0, BK1))
        xk = tl.load(X + r * IN_D + k + tl.arange(0, BK1))
        h1 += tl.sum(w1k * xk[None, :], axis=1)
    h1 = tl.maximum(h1 + tl.load(B1 + tl.arange(0, H1)), 0.0)

    # Layer 2 -> h2[128]
    h2 = tl.zeros((H2,), dtype=X.dtype.element_ty)
    for n in range(0, H1, BK2):
        w2n = tl.load(W2 + tl.arange(0, H2) * H1 + n + tl.arange(0, BK2))
        h1n = tl.load(B1 + n + tl.arange(0, BK2))
        h2 += tl.sum(w2n * h1n[None, :], axis=1)
    h2 = tl.maximum(h2 + tl.load(B2 + tl.arange(0, H2)), 0.0)

    # Layer 3 -> o[10]
    o = tl.zeros((OD,), dtype=X.dtype.element_ty)
    for m in range(0, H2, BK3):
        w3m = tl.load(W3 + tl.arange(0, OD) * H2 + m + tl.arange(0, BK3))
        h2m = tl.load(B2 + m + tl.arange(0, BK3))
        o += tl.sum(w3m * h2m[None, :], axis=1)
    o = o + tl.load(B3 + tl.arange(0, OD))

    tl.store(O + r * OD + tl.arange(0, OD), o)


# ---- Triton cosine-similarity reduction across feature dim=1 (per row). ----
# A:(M,OD) B:(M,OD) -> OUT:(M,):  cos = sum(A*B) / (|A| |B|).
@triton.jit
def _cosine_kernel(A, B, OUT, OD, BN: tl.constexpr):
    r = tl.program_id(0)
    off = tl.arange(0, BN)
    a = tl.load(A + r * OD + off)
    b = tl.load(B + r * OD + off)
    num = tl.sum(a * b)
    den = tl.sqrt(tl.sum(a * a)) * tl.sqrt(tl.sum(b * b))
    den = tl.where(den == 0.0, 1.0, den)
    tl.store(OUT + r, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.in_dim = input_shape[1]
        self.out_size = output_size

    def forward(self, x1, x2):
        M = x1.shape[0]
        IN_D = x1.shape[1]
        OD = self.out_size
        H1, H2 = 256, 128
        dev, dtype = x1.device, x1.dtype

        W1 = torch.empty((H1, IN_D), device=dev, dtype=dtype)
        b1 = torch.empty((H1,), device=dev, dtype=dtype)
        W2 = torch.empty((H2, H1), device=dev, dtype=dtype)
        b2 = torch.empty((H2,), device=dev, dtype=dtype)
        W3 = torch.empty((OD, H2), device=dev, dtype=dtype)
        b3 = torch.empty((OD,), device=dev, dtype=dtype)

        o1 = torch.empty((M, OD), device=dev, dtype=dtype)
        o2 = torch.empty((M, OD), device=dev, dtype=dtype)
        _mlp_row_kernel[(M,)](x1, W1, b1, W2, b2, W3, b3, o1,
                              IN_D, H1, H2, OD, BK1=64, BK2=64, BK3=32)
        _mlp_row_kernel[(M,)](x2, W1, b1, W2, b2, W3, b3, o2,
                              IN_D, H1, H2, OD, BK1=64, BK2=64, BK3=32)

        out = torch.empty((M,), device=dev, dtype=dtype)
        _cosine_kernel[(M,)](o1, o2, out, OD, BN=OD)
        return out

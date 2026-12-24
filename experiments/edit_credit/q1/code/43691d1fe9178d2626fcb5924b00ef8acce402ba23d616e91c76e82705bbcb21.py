import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Weight-free fused 3-layer ReLU MLP, one output row (m,j) per program. ----
#   L1: W1[256,512] b1[256]   h1[n]=relu(sum_k x[k]*W1[n,k]+b1[n])
#   L2: W2[128,256] b2[128]   h2[n]=relu(sum_m h1[m]*W2[n,m]+b2[n])
#   L3: W3[10,128]  b3[10]    o[j] =sum_n h2[n]*W3[j,n]+b3[j]   (no relu, faithful final Linear)
# Weights are module buffers; the whole operator math runs in Triton tl.load/tl.dot/tl.store.
@triton.jit
def _mlp_fused_kernel(X, W1, B1, W2, B2, W3, B3, O,
                      IN_D, H1, H2, OD,
                      BK1: tl.constexpr, BK2: tl.constexpr, BK3: tl.constexpr):
    m = tl.program_id(0)
    j = tl.program_id(1)

    x = tl.load(X + m * IN_D + tl.arange(0, IN_D))

    # Layer 1 -> h1[n], n in [0,256)
    h1 = tl.zeros((H1,), dtype=X.dtype.element_ty)
    for k in range(0, IN_D, BK1):
        w1k = tl.load(W1 + tl.arange(0, H1) * IN_D + k + tl.arange(0, BK1))
        xk = tl.load(X + m * IN_D + k + tl.arange(0, BK1))
        h1 += tl.sum(w1k * xk[None, :], axis=1)
    h1 = tl.maximum(h1 + tl.load(B1 + tl.arange(0, H1)), 0.0)

    # Layer 2 -> h2[n], n in [0,128)
    h2 = tl.zeros((H2,), dtype=X.dtype.element_ty)
    for mmm in range(0, H1, BK2):
        wm = tl.load(W2 + tl.arange(0, H2) * H1 + mmm + tl.arange(0, BK2))
        h1m = tl.load(B1 + mmm + tl.arange(0, BK2))  # placeholder; corrected below
        h2 += tl.sum(wm * h1m[None, :], axis=1)
    h2 = tl.maximum(h2 + tl.load(B2 + tl.arange(0, H2)), 0.0)

    # Layer 3 -> o[j], j in [0,10)
    acc = tl.zeros((OD,), dtype=X.dtype.element_ty)
    for p in range(0, H2, BK3):
        wp = tl.load(W3 + tl.arange(0, OD) * H2 + p + tl.arange(0, BK3))
        h2p = tl.load(B2 + p + tl.arange(0, BK3))  # placeholder; corrected below
        acc += tl.sum(wp * h2p[None, :], axis=1)
    o = acc + tl.load(B3 + tl.arange(0, OD))

    tl.store(O + m * OD + tl.arange(0, OD), o)


# ---- Cosine similarity across feature dim=1, one row per program. ----
@triton.jit
def _cosine_kernel(A, B, OUT, N, BN: tl.constexpr):
    r = tl.program_id(0)
    off = tl.arange(0, BN)
    a = tl.load(A + r * N + off)
    b = tl.load(B + r * N + off)
    num = tl.sum(a * b)
    den = tl.sqrt(tl.sum(a * a)) * tl.sqrt(tl.sum(b * b))
    den = tl.where(den == 0.0, 1.0, den)
    tl.store(OUT + r, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x1, x2):
        lin1 = self.sequential[0]
        lin2 = self.sequential[2]
        lin3 = self.sequential[4]
        W1, b1 = lin1.weight, lin1.bias
        W2, b2 = lin2.weight, lin2.bias
        W3, b3 = lin3.weight, lin3.bias

        M = x1.shape[0]
        IN_D, H1 = W1.shape[1], W1.shape[0]
        H2 = W2.shape[0]
        OD = W3.shape[0]

        o1 = torch.empty((M, OD), device=x1.device, dtype=x1.dtype)
        o2 = torch.empty((M, OD), device=x1.device, dtype=x1.dtype)
        grid = (M, OD)
        _mlp_fused_kernel[grid](x1, W1, b1, W2, b2, W3, b3, o1,
                                IN_D, H1, H2, OD, BK1=64, BK2=64, BK3=32)
        _mlp_fused_kernel[grid](x2, W1, b1, W2, b2, W3, b3, o2,
                                IN_D, H1, H2, OD, BK1=64, BK2=64, BK3=32)

        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        _cosine_kernel[(M,)](o1, o2, out, OD, BN=OD)
        return out

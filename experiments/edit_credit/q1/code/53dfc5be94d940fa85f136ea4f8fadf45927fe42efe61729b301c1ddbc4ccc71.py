import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(X, OUT, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    r = e / s
    r = tl.maximum(r, 0.0)
    tl.store(OUT + row * n_cols + offs, r, mask=mask)


@triton.jit
def _linear_kernel(A, W, BIAS, OUT,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, 128)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, 128):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :]).to(tl.float32)
        w = tl.load(W + (k + rk)[:, None] * N + rn[None, :]).to(tl.float32)
        acc += tl.sum(a[:, :, None] * w[None, :, :], axis=1)
    b = tl.load(BIAS + rn)
    acc += b[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc.to(OUT.dtype.element_ty))


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        B, K = x.shape
        N = self.fc.out_features
        s = torch.empty_like(x)
        _softmax_clamp_kernel[(B,)](x, s, K, BLOCK_SIZE=_next_pow2(K))
        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BM, BN = 16, 32
        _linear_kernel[(triton.cdiv(B, BM), triton.cdiv(N, BN))](
            s, self.fc.weight, self.fc.bias, out, B, N, K, BM=BM, BN=BN)
        return out

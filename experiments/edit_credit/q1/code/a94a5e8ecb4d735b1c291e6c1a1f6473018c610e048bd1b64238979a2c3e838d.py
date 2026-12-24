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
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * N
    b = tl.load(BIAS + rn)
    acc += b[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc)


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
        s32 = s.to(torch.float32)
        w32 = torch.mm(s32, self.fc.weight.to(torch.float32).t())
        out = torch.empty((B, N), dtype=torch.float32, device=x.device)
        BM, BN, BK = 16, 32, 64
        _linear_kernel[(triton.cdiv(B, BM), triton.cdiv(N, BN))](
            s32, w32, self.fc.bias, out, B, N, K, BM=BM, BN=BN, BK=BK)
        return out.to(x.dtype)

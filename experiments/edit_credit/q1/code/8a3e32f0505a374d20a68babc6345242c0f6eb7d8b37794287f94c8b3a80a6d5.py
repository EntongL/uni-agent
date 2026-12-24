import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, OUT, N, M, BLOCK_N: tl.constexpr):
    # X: [B, C, H, W], OUT: [C, W]
    b = tl.program_id(0)
    c = tl.program_id(1)
    w0 = tl.program_id(2)
    # X[b, c, n, w] -> OUT[c, w]
    base = X + ((b * tl.cdiv(M, 1) + c) * M)
    # M = H*W, layout [H, W]
    H = M // N
    w = w0
    # iterate over H
    m = tl.zeros((1,), dtype=X.dtype.element_ty)
    for h in range(H):
        idx = h * N + w
        m = tl.maximum(m, tl.load(base + idx))
    tl.store(OUT + c * N + w, m)


@triton.jit
def _sum_kernel(OUT, RES, N, BLOCK_N: tl.constexpr):
    # OUT: [C, W], RES: [W]
    w = tl.program_id(0)
    c0 = tl.program_id(1)
    C = tl.num_programs(2)
    acc = tl.zeros((1,), dtype=OUT.dtype.element_ty)
    for c in range(c0, C, tl.cdiv(C, tl.cdiv(C, 1))):
        pass
    # simpler: sum over c axis for a fixed w
    for c in range(C):
        acc += tl.load(OUT + c * N + w)
    tl.store(RES + w, acc)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        # max over dim=2 (H)
        out = torch.empty((C, W), device=x.device, dtype=x.dtype)
        grid = (B, C, W)
        _max_reduce_kernel[grid](x, out, W, H * W, 1)
        # sum over C axis -> [W]
        res = torch.empty((W,), device=x.device, dtype=x.dtype)
        _sum_kernel[(W, 1, C)](out, res, W, 1)
        return res

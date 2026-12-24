import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(X, M, H, W, C, R):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W
    base = (b * H + h) * W + w
    m = tl.full((), float("-inf"), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        v = tl.load(X + (base + c * R))
        m = tl.maximum(m, v)
    tl.store(M + pid, m)


@triton.jit
def _mulmax_kernel(X, M, OUT, H, W, C, R, sf, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_elem = tl.cdiv(H * W, BLOCK)
    chunk = pid // n_elem
    rem = pid % n_elem
    b = chunk // C
    c = chunk % C
    base = (b * H + c) * W
    for s in tl.range(0, n_elem):
        offs = rem * BLOCK + s * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H * W
        h = offs // W
        w = offs % W
        x = tl.load(X + base + offs, mask=mask)
        m = tl.load(M + ((b * H + h) * W + w), mask=mask)
        y = x * sf * m
        tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        C = x.shape[self.dims]
        R = x.stride(self.dims)
        H = x.shape[self.dims + 1]
        W = x.shape[self.dims + 2]
        M = torch.empty((x.shape[0] * H * W,), device=x.device, dtype=x.dtype)
        _max_reduce_kernel[(x.shape[0] * H * W,)](x, M, H, W, C, R)
        out = torch.empty_like(x)
        BLOCK = 256
        n_elem = (H * W + BLOCK - 1) // BLOCK
        _mulmax_kernel[(x.shape[0] * C * n_elem,)](x, M, out, H, W, C, R, self.scaling_factor, BLOCK=BLOCK)
        return out

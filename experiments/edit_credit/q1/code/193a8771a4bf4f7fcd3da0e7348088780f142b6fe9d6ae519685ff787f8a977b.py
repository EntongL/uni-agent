import torch
import triton
import triton.language as tl


@triton.jit
def _k1d_sorted_add(x_ptr, out_ptr, N, ADDEND, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N, other=float('inf'))
    if BLOCK == 1:
        tl.store(out_ptr, tl.load(x_ptr) + ADDEND)
        return
    for k in tl.range(0, BLOCK):
        lo = tl.min(tl.where(offs < k, float('inf'), x), 0)
        hi = tl.max(tl.where(offs >= k, float('-inf'), x), 0)
        tl.store(out_ptr + k, lo + ADDEND, mask=k < N)
        tl.store(out_ptr + (N - 1 - k), hi + ADDEND, mask=k < N)


@triton.jit
def _k2d_sorted_add(x_ptr, out_ptr, M, N, ADDEND, BLOCK: tl.constexpr):
    pidr = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    rmask = pidr < M
    x = tl.load(x_ptr + (pidr * N + offs)[None, :], mask=(rmask[:, None] & (offs[None, :] < N)), other=float('inf'))
    for k in tl.range(0, BLOCK):
        lo = tl.min(tl.where(offs[None, :] < k, float('inf'), x), 1)
        hi = tl.max(tl.where(offs[None, :] >= k, float('-inf'), x), 1)
        tl.store(out_ptr + (pidr * N + k), lo + ADDEND, mask=rmask)
        tl.store(out_ptr + (pidr * N + (N - 1 - k)), hi + ADDEND, mask=rmask)


def _pow2_const(N):
    if N <= 1:
        return 1
    b = 1
    while b < N:
        b *= 2
    return b


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        xp = x.contiguous()
        if xp.dim() == 1:
            N = xp.numel()
            BLOCK = _pow2_const(N)
            out = torch.empty_like(xp)
            _k1d_sorted_add[(1,)](xp, out, N, float(self.addend.item()), BLOCK)
            return out
        else:
            M, N = xp.shape
            BLOCK = _pow2_const(N)
            out = torch.empty_like(xp)
            _k2d_sorted_add[(M,)](xp, out, M, N, float(self.addend.item()), BLOCK)
            return out

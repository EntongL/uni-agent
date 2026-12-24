import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(x_ptr, yshift_ptr, hist_ptr, N, s, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ys = x + s
    tl.store(yshift_ptr + offs, ys, mask=mask)
    b = tl.floor(ys * 10.0 + 1e-12).to(tl.int32)
    valid = (ys >= 0.0) & (ys < 1.0)
    binv = tl.where(valid, tl.where(b < 0, 0, tl.where(b > 9, 9, b)), 0)
    binv = tl.where(valid, binv, 10)
    c0 = tl.sum(tl.where(binv == 0, 1, 0))
    c1 = tl.sum(tl.where(binv == 1, 1, 0))
    c2 = tl.sum(tl.where(binv == 2, 1, 0))
    c3 = tl.sum(tl.where(binv == 3, 1, 0))
    c4 = tl.sum(tl.where(binv == 4, 1, 0))
    c5 = tl.sum(tl.where(binv == 5, 1, 0))
    c6 = tl.sum(tl.where(binv == 6, 1, 0))
    c7 = tl.sum(tl.where(binv == 7, 1, 0))
    c8 = tl.sum(tl.where(binv == 8, 1, 0))
    c9 = tl.sum(tl.where(binv == 9, 1, 0))
    tl.atomic_add(hist_ptr + 0, c0)
    tl.atomic_add(hist_ptr + 1, c1)
    tl.atomic_add(hist_ptr + 2, c2)
    tl.atomic_add(hist_ptr + 3, c3)
    tl.atomic_add(hist_ptr + 4, c4)
    tl.atomic_add(hist_ptr + 5, c5)
    tl.atomic_add(hist_ptr + 6, c6)
    tl.atomic_add(hist_ptr + 7, c7)
    tl.atomic_add(hist_ptr + 8, c8)
    tl.atomic_add(hist_ptr + 9, c9)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = float(add_scalar)

    def forward(self, x):
        dev = x.device
        xf = x.to(torch.float32)
        yshift = torch.empty_like(xf)
        hist = torch.zeros(10, dtype=torch.int32, device=dev)
        N = xf.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_histc_kernel[grid](xf, yshift, hist, N, self.add_scalar, BLOCK_SIZE=BLOCK_SIZE)
        return hist.to(torch.float32)

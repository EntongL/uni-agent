import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgp_rs_row(xr, orow, L, OL):
    r = tl.arange(0, 256)
    m0r = (r < OL)
    v0 = tl.zeros((256,), tl.float32)
    for o in range(OL):
        m = (r == o)
        v0 = tl.where(m, tl.rsqrt(tl.abs(tl.load(xr + (2 * o - 1))) + 1e-5), v0)
    v2 = tl.zeros((256,), tl.float32)
    for o in range(OL):
        m = (r == o)
        v2 = tl.where(m, tl.rsqrt(tl.abs(tl.load(xr + (2 * o + 1))) + 1e-5), v2)
    v1 = tl.zeros((256,), tl.float32)
    for o in range(OL):
        m = (r == o)
        v1 = tl.where(m, tl.rsqrt(tl.abs(tl.load(xr + (2 * o))) + 1e-5), v1)
    v3 = tl.zeros((256,), tl.float32)
    for o in range(OL):
        m = (r == o)
        v3 = tl.where(m, tl.rsqrt(tl.abs(tl.load(xr + (2 * o + 2))) + 1e-5), v3)
    m0 = ((2 * r - 1) >= 0) & ((2 * r - 1) < L)
    m1 = ((2 * r) >= 0) & ((2 * r) < L)
    m2 = ((2 * r + 1) >= 0) & ((2 * r + 1) < L)
    m3 = ((2 * r + 2) >= 0) & ((2 * r + 2) < L)
    cnt = (m0 + m1 + m2 + m3).to(tl.float32)
    num = tl.where(m0, v0, 0.0) + tl.where(m1, v1, 0.0) + tl.where(m2, v2, 0.0) + tl.where(m3, v3, 0.0)
    val = num / cnt
    tl.store(orow + r, val.to(orow.dtype.element_ty), mask=m0r)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        PD = self.padding
        OL = (L + 2 * PD - KS) // ST + 1
        o = torch.empty((B, C, OL), device=x.device, dtype=x.dtype)
        _avgp_rs_row[(B * C,)](x, o, L, OL)
        return o

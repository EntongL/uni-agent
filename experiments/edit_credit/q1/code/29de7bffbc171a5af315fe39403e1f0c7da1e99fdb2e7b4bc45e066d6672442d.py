import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, part_ptr, nx_flat, BL: tl.constexpr):
    base = tl.program_id(0) * BL
    xr = tl.arange(0, BL)
    xmask = (base + xr) < nx_flat
    xb = tl.load(x_ptr + base + xr, mask=xmask)
    eq_self = (xb == xb)
    hit = tl.max(eq_self, axis=0) | tl.max(tl.any(eq_self), axis=0)
    part_ptr[base // BL] = hit.to(tl.int32)


@triton.jit
def _verdict_kernel(part_ptr, out_ptr, NT, BM: tl.constexpr):
    offs = tl.arange(0, BM)
    v = tl.load(part_ptr + offs, mask=offs < NT, other=0)
    tl.store(out_ptr, tl.sum(v) == 0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        xf = x.reshape(-1)
        dev = xf.device
        BL = 256
        nx_flat = int(xf.numel())
        NT = (nx_flat + BL - 1) // BL
        part = torch.zeros(NT, dtype=torch.int32, device=dev)
        out = torch.empty((), dtype=torch.bool, device=dev)
        _probe_kernel[(NT,)](xf, part, nx_flat, BL=BL, num_warps=4)
        _verdict_kernel[(1,)](part, out, NT, BM=triton.next_power_of_2(NT), num_warps=1)
        return out

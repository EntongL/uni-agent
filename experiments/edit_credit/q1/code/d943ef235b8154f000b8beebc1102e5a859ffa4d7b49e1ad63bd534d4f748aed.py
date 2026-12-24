import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tile_isin_any_kernel(
    x_ptr,
    e_ptr,
    part_ptr,
    nx_flat,
    ne,
    BL: tl.constexpr,
    BE: tl.constexpr,
    NE: tl.constexpr,
):
    base = tl.program_id(0) * BL
    xmask = (base + tl.arange(0, BL)) < nx_flat
    xb = tl.load(x_ptr + base + tl.arange(0, BL), mask=xmask, other=float("-inf"))
    hit = tl.zeros((BL,), dtype=tl.int1)
    for es in tl.static_range(0, NE, BE):
        eoff = es + tl.arange(0, BE)
        emask = eoff < ne
        ev = tl.load(e_ptr + eoff, mask=emask, other=float("-inf"))
        eq = tl.broadcast_to(xb[:, None], (BL, BE)) == tl.broadcast_to(ev[None, :], (BL, BE))
        eq = tl.where(emask[None, :], eq, False)
        hit = hit | tl.max(eq, axis=1)
    part_ptr[base // BL] = tl.max(hit)


@triton.jit
def _final_or_kernel(part_ptr, out_ptr, NT, BM: tl.constexpr):
    offs = tl.arange(0, BM)
    v = tl.load(part_ptr + offs, mask=offs < NT, other=0)
    tl.store(out_ptr, tl.max(v))


def _triton_isin_any(x, elements):
    xf = x.reshape(-1)
    dev = xf.device
    out = torch.empty((), dtype=torch.bool, device=dev)
    BL = 256
    BE = 64
    ne = int(elements.numel())
    nx_flat = int(xf.numel())
    NT = (nx_flat + BL - 1) // BL
    part = torch.zeros(NT, dtype=torch.int32, device=dev)
    _tile_isin_any_kernel[(NT,)](
        xf, elements, part, nx_flat, ne, BL=BL, BE=BE, NE=triton.next_power_of_2(ne),
        num_warps=4, num_stages=2,
    )
    BM = triton.next_power_of_2(NT)
    _final_or_kernel[(1,)](part, out, NT, BM=BM, num_warps=1)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        return _triton_isin_any(x, elements)

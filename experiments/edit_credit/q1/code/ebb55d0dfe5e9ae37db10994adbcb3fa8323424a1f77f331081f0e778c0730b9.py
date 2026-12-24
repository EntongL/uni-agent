import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cexp_kernel(xr_ptr, xi_ptr, out_ptr, total, BLOCK: tl.constexpr):
    # xr_ptr / xi_ptr: contiguous float32 real and imag parts of the complex input.
    # out_ptr: float32 output, interleaved (real, imag) pairs, 2*total elements.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    tile_count = tl.cdiv(total, num_progs * BLOCK)
    for t in range(tile_count):
        base = (t * num_progs + pid) * BLOCK
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        real = tl.load(xr_ptr + offs, mask=mask, other=0.0)
        imag = tl.load(xi_ptr + offs, mask=mask, other=0.0)
        er = tl.exp(real)
        out_real = er * tl.cos(imag)
        out_imag = er * tl.sin(imag)
        tl.store(out_ptr + 2 * offs, out_real, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xr = x.real.contiguous()
        xi = x.imag.contiguous()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 64
        grid = (256,)
        _cexp_kernel[grid](xr, xi, out, total, BLOCK=BLOCK, num_warps=2)
        return out

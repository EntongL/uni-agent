import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(xf_ptr, out_ptr, total, BLOCK: tl.constexpr):
    # xf_ptr is a float32 view of the complex64 input, laid out as
    # interleaved (real, imag) pairs: xf[2*i] = real, xf[2*i+1] = imag.
    # total is the number of complex elements.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    tile_count = tl.cdiv(total, num_progs * BLOCK)
    for t in range(tile_count):
        base = (t * num_progs + pid) * BLOCK
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        real = tl.load(xf_ptr + 2 * offs, mask=mask, other=0.0)
        imag = tl.load(xf_ptr + 2 * offs + 1, mask=mask, other=0.0)
        er = tl.exp(real)
        out_real = er * tl.cos(imag)
        out_imag = er * tl.sin(imag)
        tl.store(out_ptr + 2 * offs, out_real, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = torch.view_as_real(x).reshape(-1)
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 64
        grid = (256,)
        _exp_view_as_real_kernel[grid](xf, out, total, BLOCK=BLOCK, num_warps=2)
        return out

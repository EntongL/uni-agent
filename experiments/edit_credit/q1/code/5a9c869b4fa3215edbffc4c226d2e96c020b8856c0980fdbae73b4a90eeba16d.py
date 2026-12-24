import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # x is complex64: stored as interleaved (real, imag) float32 pairs.
    # Treat as float32 view: element 2*i = real, 2*i+1 = imag.
    # We load the complex as two float32 via a float pointer.
    # x_ptr points to complex64; reinterpret as float32.
    x_f = tl.cast(x_ptr, tl.pointer_type(tl.float32))
    real = tl.load(x_f + 2 * offs, mask=mask, other=0.0)
    imag = tl.load(x_f + 2 * offs + 1, mask=mask, other=0.0)
    # exp of complex: exp(real) * (cos(imag) + i*sin(imag))
    er = tl.exp(real)
    cr = tl.cos(imag)
    sr = tl.sin(imag)
    out_real = er * cr
    out_imag = er * sr
    # out is view_as_real result: shape (..., 2) float32, contiguous.
    # out element 2*i = out_real, 2*i+1 = out_imag
    out_f = tl.cast(out_ptr, tl.pointer_type(tl.float32))
    tl.store(out_f + 2 * offs, out_real, mask=mask)
    tl.store(out_f + 2 * offs + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 1024
        grid = (256,)
        _exp_view_as_real_kernel[grid](x, out, total, BLOCK=BLOCK, num_warps=4)
        return out

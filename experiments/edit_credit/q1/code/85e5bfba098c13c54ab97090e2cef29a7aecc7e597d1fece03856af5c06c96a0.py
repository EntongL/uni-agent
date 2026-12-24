import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    # x is complex64 viewed as two interleaved float32 (real, imag)
    re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
    # exp of complex: e^(re) * (cos(im) + i*sin(im))
    mag = tl.exp(re)
    out_re = mag * tl.cos(im)
    out_im = mag * tl.sin(im)
    # output is float32 of shape (..., 2); element i maps to out[2*i], out[2*i+1]
    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        x_flat = x.view(torch.float32)
        BLOCK = 1024
        grid = (256,)
        _exp_view_as_real_kernel[grid](x_flat, out, numel, BLOCK=BLOCK)
        return out

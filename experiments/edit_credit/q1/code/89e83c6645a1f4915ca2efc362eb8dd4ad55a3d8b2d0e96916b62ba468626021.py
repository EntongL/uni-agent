import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # x_ptr is complex64: real at 2*offs, imag at 2*offs+1
    re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)

    # complex exp: e^(re + i*im) = e^re * (cos(im) + i sin(im))
    er = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)
    out_re = er * c
    out_im = er * s

    # out is float32 with trailing dim 2: out[offs, 0]=re, out[offs,1]=im
    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        out = torch.empty(shape + (2,), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

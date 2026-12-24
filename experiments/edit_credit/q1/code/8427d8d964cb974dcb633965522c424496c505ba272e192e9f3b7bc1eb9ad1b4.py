import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(f32_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # f32_ptr: the complex64 buffer reinterpreted as a flat float32 tensor.
    #   element k (of N complex values) -> real at 2k, imag at 2k+1.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    re = tl.load(f32_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(f32_ptr + 2 * offs + 1, mask=mask, other=0.0)

    # complex exp: e^(re + i*im) = e^re * (cos(im) + i sin(im))
    er = tl.exp(re)
    out_re = er * tl.cos(im)
    out_im = er * tl.sin(im)

    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        out = torch.empty(shape + (2,), dtype=torch.float32, device=x.device)
        # complex64 is two float32 in memory; view the storage as flat float32.
        f32 = x.view(torch.float32).reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](f32, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

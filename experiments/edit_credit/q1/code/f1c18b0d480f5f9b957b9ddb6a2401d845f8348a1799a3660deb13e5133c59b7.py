import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    # x is complex64 (float32 real, float32 imag interleaved).
    # torch.exp on complex64 uses the double-precision complex exp algorithm:
    #   r = exp(re - |im|), c = cos(im), s = sin(im)
    #   out.real = r*c (0 if re-|im| < -1e19), out.imag = r*s (same guard)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    re = tl.load(X + offs * 2, mask=mask)
    im = tl.load(X + offs * 2 + 1, mask=mask)
    im_abs = tl.abs(im)
    t = re - im_abs
    r = tl.exp(t)
    c = tl.cos(im)
    s = tl.sin(im)
    guard = t >= -1e19
    ce = tl.where(guard, r * c, 0.0)
    si = tl.where(guard, r * s, 0.0)
    tl.store(Out + offs, ce, mask=mask)
    tl.store(Out + N + offs, si, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = x.numel()
        out = torch.empty((2,) + shape, dtype=x.real.dtype, device=x.device)
        xv = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xv, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

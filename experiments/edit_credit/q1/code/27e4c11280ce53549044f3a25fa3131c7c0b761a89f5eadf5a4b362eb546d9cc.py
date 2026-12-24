import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    re = tl.load(X + offs, mask=mask, other=0.0)
    im = tl.load(X + offs + N, mask=mask, other=0.0)
    # exp of complex: e^(a+bi) = e^a * (cos b + i sin b)
    ea = tl.exp(re)
    out_re = ea * tl.cos(im)
    out_im = ea * tl.sin(im)
    tl.store(Out + offs, out_re, mask=mask)
    tl.store(Out + offs + N, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty((N, 2), dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _exp_view_as_real_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out.view(*shape, 2)

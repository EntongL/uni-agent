import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X is float32 view of complex64 storage: interleaved [re0, im0, re1, im1, ...]
    # length 2*N. Out is [N, 2] = [re0, im0, re1, im1, ...]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    re = tl.load(X + 2 * offs, mask=mask, other=0.0)
    im = tl.load(X + 2 * offs + 1, mask=mask, other=0.0)
    ea = tl.exp(re)
    out_re = ea * tl.cos(im)
    out_im = ea * tl.sin(im)
    tl.store(Out + 2 * offs, out_re, mask=mask)
    tl.store(Out + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty((N, 2), dtype=torch.float32, device=x.device)
        xflat = x.view(torch.float32).reshape(-1)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _exp_view_as_real_kernel[grid](xflat, out, N, BLOCK=BLOCK)
        return out.view(*shape, 2)

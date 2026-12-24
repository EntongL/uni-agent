import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, N):
    # x is complex64 of shape (B, H, W); treat as real float32 of 2*N elements
    # out is float32 of shape (B, H, W, 2)
    # exp(complex) = exp(re) * (cos(im) + i*sin(im))
    # view_as_real gives [re', im'] = [exp(re)*cos(im), exp(re)*sin(im)]
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    mask = offs < N
    re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
    im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
    exp_re = tl.exp(re)
    out_re = exp_re * tl.cos(im)
    out_im = exp_re * tl.sin(im)
    tl.store(out_ptr + 2 * offs, out_re, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = x.numel()
        out = torch.empty(shape + (2,), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(N, 256),)
        _exp_view_as_real_kernel[grid](x, out, N)
        return out

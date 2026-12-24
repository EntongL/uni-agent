import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, N):
    # x_ptr is float32 view of complex64 data (2*N elements)
    # out is float32 of shape (B, H, W, 2)
    pid = tl.program_id(0)
    offs = pid * 512 + tl.arange(0, 512)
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
        x_real = x.view(torch.float32)
        out = torch.empty(shape + (2,), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(N, 512),)
        _exp_view_as_real_kernel[grid](x_real, out, N)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(in_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    c = tl.arange(0, 2)
    mask = (offs < total)[:, None]
    ptrs = in_ptr + (2 * offs)[:, None] + c[None, :]
    vals = tl.load(ptrs, mask=mask)
    re, im = tl.split(vals)
    e = tl.exp(re)
    c_re = tl.cos(im)
    s_im = tl.sin(im)
    res = tl.join(e * c_re, e * s_im)
    optrs = out_ptr + (2 * offs)[:, None] + c[None, :]
    tl.store(optrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total = x.numel()
        x_f32 = x.view(torch.float32)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x_f32, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

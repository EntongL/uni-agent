import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(in_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    # in_ptr points at complex64 data (two contiguous float32 per element)
    re_ptr = in_ptr + 2 * offs
    im_ptr = in_ptr + 2 * offs + 1
    re = tl.load(re_ptr, mask=mask)
    im = tl.load(im_ptr, mask=mask)
    e = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)
    # out_ptr points at float32 output; element layout is [re0, im0, re1, im1, ...]
    o_re = out_ptr + 2 * offs
    o_im = out_ptr + 2 * offs + 1
    tl.store(o_re, e * c, mask=mask)
    tl.store(o_im, e * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

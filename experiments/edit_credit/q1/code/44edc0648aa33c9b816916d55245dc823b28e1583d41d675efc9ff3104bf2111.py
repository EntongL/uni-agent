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
    # in_ptr points at float32 reinterpretation of complex64 data
    # (two contiguous float32 per complex element: re, im)
    re = tl.load(in_ptr + 2 * offs, mask=mask)
    im = tl.load(in_ptr + 2 * offs + 1, mask=mask)
    e = tl.exp(re)
    c = tl.cos(im)
    s = tl.sin(im)
    # out_ptr points at float32 output; element layout [re0, im0, re1, im1, ...]
    tl.store(out_ptr + 2 * offs, e * c, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, e * s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total = x.numel()
        # reinterpret complex64 buffer as float32 (2 float32 per complex element)
        x_f32 = x.view(torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x_f32, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

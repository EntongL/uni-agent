import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    for base in range(0, numel, num_progs * BLOCK):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        re = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
        im = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
        mag = tl.exp(re)
        out_re = mag * tl.cos(im)
        out_im = mag * tl.sin(im)
        tl.store(out_ptr + 2 * offs, out_re, mask=mask)
        tl.store(out_ptr + 2 * offs + 1, out_im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        x_flat = x.view(torch.float32)
        BLOCK = 128
        grid = (256,)
        _exp_view_as_real_kernel[grid](x_flat, out, numel, BLOCK=BLOCK)
        return out

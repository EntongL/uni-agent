import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(real_ptr, imag_ptr, out_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    real = tl.load(real_ptr + offs, mask=mask, other=0.0)
    imag = tl.load(imag_ptr + offs, mask=mask, other=0.0)
    er = tl.exp(real)
    out_real = er * tl.cos(imag)
    out_imag = er * tl.sin(imag)
    tl.store(out_ptr + 2 * offs, out_real, mask=mask)
    tl.store(out_ptr + 2 * offs + 1, out_imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        total = x.numel()
        BLOCK = 1024
        grid = (256,)
        _exp_view_as_real_kernel[grid](x.real, x.imag, out, total, BLOCK=BLOCK, num_warps=4)
        return out

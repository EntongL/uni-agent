import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(xp, yp, op, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    a = tl.load(xp + offs, mask=mask)
    b = tl.load(yp + offs, mask=mask)
    ea = tl.exp(a)
    re = ea * tl.cos(b)
    im = ea * tl.sin(b)
    out = 2 * offs
    tl.store(op + out, re, mask=mask)
    tl.store(op + out + 1, im, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H, W, 2), dtype=torch.float32, device=x.device)
        flat = x.reshape(-1)
        xp = flat.view(torch.float32)[0::2]
        yp = flat.view(torch.float32)[1::2]
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xp, yp, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

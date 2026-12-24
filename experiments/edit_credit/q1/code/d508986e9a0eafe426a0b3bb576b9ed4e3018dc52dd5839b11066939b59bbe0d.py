import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(xp, op, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    a = tl.load(xp + offs, mask=mask)
    m = tl.max(tl.abs(a))
    tl.store(op + 0, m, mask=offs == 0)
    tl.store(op + 1, tl.mean(tl.abs(a)), mask=offs == 1)
    tl.store(op + 2, tl.mean(tl.abs(a) - tl.abs(a)), mask=offs == 2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        flat = x.reshape(-1)
        xp = flat.view(torch.float32)[0::2]
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _diag_kernel[grid](xp, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

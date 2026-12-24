import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_kernel(Y, OUT, S, BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    base = Y + pid_b * S
    y0 = tl.load(base + offs * 2)
    y1 = tl.load(base + offs * 2 + 1)
    tl.store(OUT + pid_b * (S // 2) + offs, (y0 + y1) * 0.5)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        y = x * torch.sigmoid(x)
        out = torch.empty((B, S // 2), dtype=x.dtype, device=x.device)
        BLOCK_S = 64
        grid = (B, triton.cdiv(S // 2, BLOCK_S))
        _avgpool1d_kernel[grid](y, out, S, BLOCK_S=BLOCK_S)
        return out

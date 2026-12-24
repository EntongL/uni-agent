import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_kernel(Xp, Op,
                    R, C,
                    R_BLOCK: tl.constexpr, C_BLOCK: tl.constexpr):
    pid_c = tl.program_id(0)
    cols = pid_c * C_BLOCK + tl.arange(0, C_BLOCK)
    col_mask = cols < C

    mean = tl.zeros((C_BLOCK,), tl.float32)
    m2 = tl.zeros((C_BLOCK,), tl.float32)
    for rb in tl.range(0, R, R_BLOCK):
        rows = rb + tl.arange(0, R_BLOCK)
        mask2 = (rows[:, None] < R) & (col_mask[None, :])
        x = tl.load(Xp + rows[:, None] * C + cols[None, :],
                    mask=mask2, other=0.0)
        mean += tl.sum(x, 0)
        m2 += tl.sum(x * x, 0)

    mean = mean / R
    var = m2 / R - mean * mean
    var = tl.maximum(var, 0.0)
    var = var * (R / (R - 1))
    std = tl.sqrt(var)
    y = tl.sin(std)
    tl.store(Op + cols, y, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim == 0:
            R = x.shape[0]
            C = x.shape[1]
            out = torch.empty((C,), device=x.device, dtype=torch.float32)
            C_BLOCK = triton.next_power_of_2(C)
            R_BLOCK = min(triton.next_power_of_2(R), max(1, triton.next_power_of_2(R)))
            grid = (triton.cdiv(C, C_BLOCK),)
            _std_sin_kernel[grid](x, out, R, C, R_BLOCK=R_BLOCK, C_BLOCK=C_BLOCK)
            return out
        else:
            x = torch.std(x, dim=self.dim)
            x = torch.sin(x)
            return x

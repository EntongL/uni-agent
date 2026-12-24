import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_ceil_flat(X, Y, R0, C0, MR: tl.constexpr, MC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * MR + tl.arange(0, MR)
    offs_c = pid_c * MC + tl.arange(0, MC)

    offs = offs_r[:, None] * C0 + offs_c[None, :]
    mask = (offs_r[:, None] < R0) & (offs_c[None, :] < C0)

    vals = tl.load(X + offs, mask=mask)
    res = tl.ceil(tl.exp(vals))
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        total = xf.numel()
        y = torch.empty(x.shape, dtype=xf.dtype, device=xf.device)

        R0 = 1
        C0 = total
        MR = 1
        MC = 32

        grid_r = 1
        grid_c = triton.cdiv(C0, MC)
        grid = (grid_r, grid_c)

        _exp_ceil_flat[grid](xf, y, R0, C0, MR=MR, MC=MC)
        return y

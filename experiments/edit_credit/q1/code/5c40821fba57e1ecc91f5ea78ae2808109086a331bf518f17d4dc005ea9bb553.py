import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(Xp, Yp, Op,
                             NX: tl.constexpr, NY: tl.constexpr,
                             BLOCK_NX: tl.constexpr, BLOCK_NY: tl.constexpr):
    pid = tl.program_id(0)
    offs_i = pid * BLOCK_NX + tl.arange(0, BLOCK_NX)
    offs_j = tl.arange(0, BLOCK_NY)

    xi = tl.load(Xp + offs_i, mask=offs_i < NX, other=0.0)[:, None]
    yj = tl.load(Yp + offs_j, mask=offs_j < NY, other=0.0)[None, :]
    combined = xi + yj
    out = tl.sigmoid(combined)

    optr = Op + offs_i[:, None] * NY + offs_j[None, :]
    mask = (offs_i[:, None] < NX) & (offs_j[None, :] < NY)
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        NX = x.numel()
        NY = y.numel()
        out = torch.empty((NX, NY), dtype=x.dtype, device=x.device)
        BLOCK_NX = 8
        BLOCK_NY = triton.next_power_of_2(NY)
        grid = (triton.cdiv(NX, BLOCK_NX),)
        _meshgrid_sigmoid_kernel[grid](x, y, out, NX, NY,
                                       BLOCK_NX=BLOCK_NX, BLOCK_NY=BLOCK_NY)
        return out

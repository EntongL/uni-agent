import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_diag_kernel(x_ptr, out_ptr, N, half, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_r = offs_r < N
    mask_c = offs_c < N
    mask2d = mask_r[:, None] & mask_c[None, :]
    diag = (offs_r[:, None] == offs_c[None, :])
    xr = tl.load(x_ptr + offs_r, mask=mask_r, other=0.0)
    xr2 = tl.load(x_ptr + offs_r + half, mask=mask_r, other=0.0)
    sig = tl.sigmoid(xr2)
    diagval = xr * sig
    val = tl.where(diag, diagval[:, None], 0.0)
    out_offs = offs_r[:, None] * N + offs_c[None, :]
    tl.store(out_ptr + out_offs, val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        half = self.input_size // 2
        N = half
        out = torch.empty((N, N), device=x.device, dtype=x.dtype)
        BR = 64 if N >= 64 else triton.next_power_of_2(N)
        BC = 64 if N >= 64 else triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BR), triton.cdiv(N, BC))
        _glu_diag_kernel[grid](x, out, N, half, BLOCK_R=BR, BLOCK_C=BC)
        return out

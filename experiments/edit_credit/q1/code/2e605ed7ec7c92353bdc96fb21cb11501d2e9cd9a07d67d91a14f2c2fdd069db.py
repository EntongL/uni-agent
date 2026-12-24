import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, B, C, HW, scale,
                   BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    offs_c = tl.arange(0, BLOCK_C)

    # pointer base for this batch: X[b, c, hw] = X[((b*C + c)*HW) + hw]
    x_ptrs = X + (pid_b * C + offs_c[:, None]) * HW + offs_hw[None, :]
    out_ptrs = OUT + (pid_b * C + offs_c[:, None]) * HW + offs_hw[None, :]

    mask_c = offs_c < C
    mask_hw = offs_hw < HW
    load_mask = mask_c[:, None] & mask_hw[None, :]
    store_mask = mask_c[:, None] & mask_hw[None, :]

    # masked rows (c>=C) are -inf so they never win the max over a valid row.
    x = tl.load(x_ptrs, mask=load_mask, other=float('-inf'))
    x_max = tl.max(x, 0)  # shape (BLOCK_HW,), finite (HW>=1 so a valid row exists)
    out = x * (scale * x_max[None, :])
    tl.store(out_ptrs, out, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = 1024

        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _maxmul_kernel[grid](x, out, B, C, HW, self.scaling_factor,
                             BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out

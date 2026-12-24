import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(
    x_ptr, out_ptr,
    HW,
    BLOCK_HW: tl.constexpr,
):
    b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    mask_hw = offs_hw < HW

    # sum over channels (axis=1) with a small channel loop; HW stays a register vector
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for c in range(0, 3):
        ptrs = x_ptr + b * 3 * HW + c * HW + offs_hw
        vals = tl.load(ptrs, mask=mask_hw, other=0.0)
        acc += vals.to(tl.float32)

    # nan_to_num default semantics: nan -> 0.0, +inf -> +FLT_MAX, -inf -> -FLT_MAX
    FLT_MAX = 3.4028234663852886e38
    is_nan = (acc != acc)
    is_pos_inf = (acc > 0.0) & (acc * 0.0 != 0.0)
    is_neg_inf = (acc < 0.0) & (acc * 0.0 != 0.0)
    acc = tl.where(is_nan, 0.0, acc)
    acc = tl.where(is_pos_inf, FLT_MAX, acc)
    acc = tl.where(is_neg_inf, -FLT_MAX, acc)

    out_ptrs = out_ptr + b * HW + offs_hw
    tl.store(out_ptrs, acc.to(out_ptrs.dtype.element_ty), mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_HW = 32
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        _sum_nan_to_num_kernel[grid](x, out, HW, BLOCK_HW=BLOCK_HW)
        return out

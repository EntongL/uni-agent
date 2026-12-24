import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(
    x_ptr, out_ptr,
    C,
    C_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, C_BLOCK)
    mask_c = offs_c < C

    ptrs = x_ptr + row * C + offs_c
    vals = tl.load(ptrs, mask=mask_c, other=0.0)
    vals = tl.where(mask_c, vals, 0.0)

    # accumulate in fp32 for precision, then cast back to the element dtype
    acc = tl.sum(vals.to(tl.float32), axis=0)

    # nan_to_num default semantics: nan -> 0.0, +inf -> +FLT_MAX, -inf -> -FLT_MAX
    FLT_MAX = 3.4028234663852886e38
    is_nan = (acc != acc)
    is_pos_inf = (acc > 0.0) & (acc * 0.0 != 0.0)
    is_neg_inf = (acc < 0.0) & (acc * 0.0 != 0.0)
    acc = tl.where(is_nan, 0.0, acc)
    acc = tl.where(is_pos_inf, FLT_MAX, acc)
    acc = tl.where(is_neg_inf, -FLT_MAX, acc)

    tl.store(out_ptr + row, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        x_flat = x.reshape(B * HW, C)
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        out_flat = out.reshape(B * HW)

        C_BLOCK = triton.next_power_of_2(C)
        grid = (B * HW,)
        _sum_nan_to_num_kernel[grid](x_flat, out_flat, C, C_BLOCK=C_BLOCK)
        return out

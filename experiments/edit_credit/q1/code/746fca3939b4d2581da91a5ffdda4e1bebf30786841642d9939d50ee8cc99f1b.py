import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_loop_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    B, C, H, W,
    HW,
    TILE_HW: tl.constexpr,
    TILE_C: tl.constexpr,
):
    b = tl.program_id(0)
    hb = tl.program_id(1)

    hw_idx = hb * TILE_HW + tl.arange(0, TILE_HW)
    mask_hw = hw_idx < HW
    h = hw_idx // W
    w = hw_idx % W

    c0 = tl.arange(0, TILE_C)
    mask_c0 = c0 < C
    wgt_all = tl.load(w_ptr + c0, mask=mask_c0, other=0.0)

    base_b = b * C * HW
    offs_c = c0[:, None] * HW
    offs_hw = (h * W + w)[None, :]
    mask2d = mask_hw[None, :] & mask_c0[:, None]
    ptrs = x_ptr + base_b + offs_c + offs_hw

    NEG = float('-inf')
    vals = tl.load(ptrs, mask=mask2d, other=NEG)
    prelu = tl.where(vals >= 0, vals, vals * wgt_all[:, None])
    prelu = tl.where(mask2d, prelu, NEG)
    m = tl.max(prelu, axis=0)
    m = tl.where(mask_hw, m, NEG)
    tl.store(out_ptr + b * HW + hw_idx, m, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)

        TILE_HW = 64
        TILE_C = triton.next_power_of_2(C)
        HW_BLOCKS = (HW + TILE_HW - 1) // TILE_HW

        _prelu_max_loop_kernel[(B, HW_BLOCKS)](
            x, self.prelu.weight.data, out,
            B, C, H, W, HW,
            TILE_HW=TILE_HW, TILE_C=TILE_C,
        )
        return out

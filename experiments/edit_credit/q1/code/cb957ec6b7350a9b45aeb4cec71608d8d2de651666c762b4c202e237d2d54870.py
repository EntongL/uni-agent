import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _prelu_relu6_2d_kernel(X_ptr, W_ptr, OUT_ptr,
                           B, C, H, W,
                           HW, total_spatial,
                           C_HW,
                           BLOCK_INNER: tl.constexpr):
    pid_c = tl.program_id(0)  # channel index
    pid_s = tl.program_id(1)  # spatial block index

    w_val = tl.load(W_ptr + pid_c)

    block_start = pid_s * BLOCK_INNER
    offsets_s = block_start + tl.arange(0, BLOCK_INNER)
    mask_s = offsets_s < total_spatial

    b_idx = offsets_s // HW
    hw_idx = offsets_s % HW

    # Global flat index in (B, C, H, W) tensor: b_idx * C_HW + pid_c * HW + hw_idx
    global_idx = b_idx * C_HW + pid_c * HW + hw_idx

    x_vals = tl.load(X_ptr + global_idx, mask=mask_s)

    # PReLU: max(0, x) + w * min(0, x)
    pos = tl.maximum(0.0, x_vals)
    neg = tl.minimum(0.0, x_vals)
    prelu_out = pos + w_val * neg

    # ReLU6: clamp to [0, 6]
    result = tl.minimum(6.0, tl.maximum(0.0, prelu_out))

    tl.store(OUT_ptr + global_idx, result, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        total_spatial = B * HW
        C_HW = C * HW
        weight = self.prelu.weight

        out = torch.empty_like(x)
        BLOCK_INNER = 2048
        grid = (C, triton.cdiv(total_spatial, BLOCK_INNER))
        _prelu_relu6_2d_kernel[grid](
            x, weight, out,
            B, C, H, W,
            HW, total_spatial, C_HW,
            BLOCK_INNER=BLOCK_INNER,
        )
        return out

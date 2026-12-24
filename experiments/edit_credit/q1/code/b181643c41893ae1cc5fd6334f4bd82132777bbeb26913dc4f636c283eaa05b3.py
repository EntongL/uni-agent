import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_2d_kernel(X, W, OUT,
                           RF, HW, F,
                           BLOCK_RF: tl.constexpr,
                           BLOCK_HW: tl.constexpr):
    pid_rf = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_rf = pid_rf * BLOCK_RF + tl.arange(0, BLOCK_RF)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    mask_rf = offs_rf < RF
    mask_hw = offs_hw < HW
    mask2d = mask_rf[:, None] & mask_hw[None, :]

    # X is shaped (RF, HW) where RF = B*F
    x_ptrs = X + offs_rf[:, None] * HW + offs_hw[None, :]
    x = tl.load(x_ptrs, mask=mask2d)

    # Feature index for each row: f = (rf // HW_per_batch) % F ...
    # Actually RF = B*F, and the tensor is (B, F, H, W) contiguously flattened to (B*F, H*W)
    # So row rf corresponds to batch b = rf // F, feature f = rf % F
    # Wait, no. (B, F, H, W) flattened to (B*F, H*W): row rf = b*F + f, so f = rf % F
    f_idx = (offs_rf % F)  # shape (BLOCK_RF,)
    w_ptrs = W + f_idx
    w = tl.load(w_ptrs, mask=mask_rf)  # shape (BLOCK_RF,)

    # PReLU: x if x > 0 else w[rf] * x
    w_bcast = w[:, None]  # (BLOCK_RF, 1)
    prelu = tl.where(x > 0, x, w_bcast * x)

    # ReLU6: min(max(prelu, 0), 6)
    relu6 = tl.minimum(tl.maximum(prelu, 0.0), 6.0)

    out_ptrs = OUT + offs_rf[:, None] * HW + offs_hw[None, :]
    tl.store(out_ptrs, relu6, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.num_features = num_features
        self.slope_init = slope_init
        self.weight = nn.Parameter(torch.full((num_features,), slope_init, dtype=torch.float32))

    def forward(self, x):
        B, F, H, W = x.shape
        HW = H * W
        RF = B * F
        x_2d = x.contiguous().view(RF, HW)
        out_2d = torch.empty_like(x_2d)

        BLOCK_RF = 64
        BLOCK_HW = 256

        grid = (triton.cdiv(RF, BLOCK_RF), triton.cdiv(HW, BLOCK_HW))
        _prelu_relu6_2d_kernel[grid](
            x_2d, self.weight, out_2d,
            RF, HW, F,
            BLOCK_RF=BLOCK_RF,
            BLOCK_HW=BLOCK_HW,
        )
        return out_2d.view(B, F, H, W)

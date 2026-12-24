import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_2d_kernel(X, W, OUT,
                           MN, HW, N,
                           BLOCK_MN: tl.constexpr,
                           BLOCK_HW: tl.constexpr):
    pid_mn = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_mn = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    # X is (MN, HW) contiguous
    x_ptrs = X + offs_mn[:, None] * HW + offs_hw[None, :]
    mask_2d = (offs_mn[:, None] < MN) & (offs_hw[None, :] < HW)
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # Feature index for each mn: n = mn % N
    feat_idx = offs_mn % N
    w = tl.load(W + feat_idx)  # shape (BLOCK_MN,)

    # PReLU: out = max(0, x) + w * min(0, x)
    pos = tl.maximum(x, 0.0)
    neg = tl.minimum(x, 0.0)
    y = pos + w[:, None] * neg

    # ReLU6: clamp(y, 0, 6)
    y = tl.minimum(tl.maximum(y, 0.0), 6.0)

    out_ptrs = OUT + offs_mn[:, None] * HW + offs_hw[None, :]
    tl.store(out_ptrs, y, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        x_shape = x.shape
        M, N, H, Wd = x_shape
        HW = H * Wd
        MN = M * N
        x_2d = x.reshape(MN, HW)
        out_2d = torch.empty_like(x_2d)

        BLOCK_MN = 8
        BLOCK_HW = 256

        grid = (triton.cdiv(MN, BLOCK_MN), triton.cdiv(HW, BLOCK_HW))

        _prelu_relu6_2d_kernel[grid](
            x_2d, self.prelu.weight, out_2d,
            MN, HW, N,
            BLOCK_MN=BLOCK_MN,
            BLOCK_HW=BLOCK_HW,
        )

        return out_2d.reshape(x_shape)

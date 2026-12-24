import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    y_ptr,
    B, C, H, W,
    CW,  # C * W
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    N = B * H * W
    if pid >= N:
        return
    # invert linear output index (b, h, w) with w fastest
    w = pid % W
    t = pid // W
    h = t % H
    b = t // H

    b0 = b * H * W + h * W + w

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    # full 3D tile: (h, c, w)
    offs = (offs_h[:, None, None] * W + offs_c[None, :, None] * W + offs_w[None, None, :])
    x3d = tl.load(x_ptr + b0 + offs)
    mx = tl.max(x3d, 1)          # reduce over c -> (BLOCK_H, BLOCK_W)
    mx = tl.log2(mx)
    tl.store(y_ptr + b0 + offs_h[:, None] * W + offs_w[None, :], mx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_W = 32
        BLOCK_H = 8
        BLOCK_C = max(1, triton.next_power_of_2(C))

        N = B * H * W
        _max_log2_kernel[(N,)](
            x, y, B, C, H, W, C * W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
        )
        return y

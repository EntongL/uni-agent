import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    N, C, H, W,
    OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    base = (pid_n * C + pid_c) * H * W

    h_start = (pid_oh * H) // OH
    h_end = ((pid_oh + 1) * H) // OH
    w_start = (pid_ow * W) // OW
    w_end = ((pid_ow + 1) * W) // OW

    w_off = tl.arange(0, BLOCK_SIZE)
    w_mask = w_off < (w_end - w_start)

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for h in range(h_start, h_end):
        row_ptrs = X + (base + h * W) + (w_start + w_off)
        vals = tl.load(row_ptrs, mask=w_mask, other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)

    count = (h_end - h_start) * (w_end - w_start)
    mean = acc / count.to(tl.float32)
    mean = tl.maximum(mean, 0.0)

    out_idx = pid_n * C * OH * OW + pid_c * OH * OW + pid_oh * OW + pid_ow
    tl.store(Y + out_idx, mean)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.kernel_size

        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(max(1, W))
        grid = (N, C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, N, C, H, W, OH, OW, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

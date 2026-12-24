import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W, KH, KW,
    HW, C_HW,
    NSP: tl.constexpr,
):
    # 2D grid: axis0 = spatial output pixels (H*W), axis1 = (n, c) pairs.
    # To stay under 65535 per axis we use grid = (H*W, N*C) but N*C=48, H*W=64008 -> too big on axis0.
    # Instead: grid = (H*W, N*C) with H*W=64008 < 65535 OK, axis1 = 48.
    pid_s = tl.program_id(0)   # spatial index over H*W
    pid_nc = tl.program_id(1)  # index over N*C

    w = pid_s % W
    h = pid_s // W
    c = pid_nc % C
    n = pid_nc // C

    base = n * C_HW + c * HW + h * W + w
    m = float("-inf")
    for kc in range(0, C):
        row = (n * C + kc) * HW + h * W + w
        for kh in range(0, KH):
            for kw in range(0, KW):
                v = tl.load(x_ptr + row + kh * W + kw)
                m = tl.maximum(m, v)

    y = tl.where(m >= 0.0, m, 0.01 * m)
    y = tl.where(y >= 0.0, y, tl.exp(y) - 1.0)

    tl.store(out_ptr + base, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        H_out = H - KH + 1
        W_out = W - KW + 1

        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        HW_out = H_out * W_out
        NC = N * C
        grid = (HW_out, NC)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            N, C, H_out, W_out, KH, KW,
            H_out * W_out, C * H_out * W_out,
            NSP=NC,
        )
        return out

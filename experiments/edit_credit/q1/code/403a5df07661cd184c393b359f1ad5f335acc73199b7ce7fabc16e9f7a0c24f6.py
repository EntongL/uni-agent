import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W, KH, KW,
    W_out, HW_out, C_HW,
    N_C: tl.constexpr,
):
    # 2D grid: axis0 = output row h (H_out), axis1 = (n, c) pair index.
    # Total programs = H_out * N*C, well under 65535.
    # Each program loops over all output columns w for its (n, c, h).
    h = tl.program_id(0)
    pid_nc = tl.program_id(1)
    c = pid_nc % C
    n = pid_nc // C

    # input base for this (n, c, h): n*C_HW + c*HW + h*W
    in_base = n * C_HW + c * HW + h * W
    # output base for this (n, c, h): n*C_HW + c*HW + h*W_out
    out_base = n * C_HW + c * HW_out + h * W_out

    for w in range(0, W_out):
        m = float("-inf")
        for kc in range(0, C):
            row = (n * C + kc) * HW + h * W + w
            for kh in range(0, KH):
                for kw in range(0, KW):
                    v = tl.load(x_ptr + row + kh * W + kw)
                    m = tl.maximum(m, v)

        y = tl.where(m >= 0.0, m, 0.01 * m)
        y = tl.where(y >= 0.0, y, tl.exp(y) - 1.0)

        tl.store(out_ptr + out_base + w, y)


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
        grid = (H_out, NC)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            N, C, H_out, W_out, KH, KW,
            W_out, HW_out, C * HW_out,
            N_C=NC,
        )
        return out

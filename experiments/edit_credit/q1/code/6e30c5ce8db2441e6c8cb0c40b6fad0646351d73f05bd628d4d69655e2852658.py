import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                              B, C, W, WOUT,
                              pad,
                              BLOCK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_w = tl.program_id(2)

    cols = pid_w * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WOUT

    # Map output column -> input column
    in_col = cols - pad
    clamped = tl.maximum(tl.minimum(in_col, W - 1), 0)

    x_row = X + (pid_b * C + pid_c) * W
    y_row = Y + (pid_b * C + pid_c) * WOUT

    vals = tl.load(x_row + clamped, mask=mask)
    tl.store(y_row + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.pad_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        pad = self.pad_size
        WOUT = W + 2 * pad
        y = torch.empty((B, C, WOUT), device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (B, C, triton.cdiv(WOUT, BLOCK))
        _replication_pad1d_kernel[grid](x, y, B, C, W, WOUT, pad, BLOCK=BLOCK)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_prelu_kernel(
    X_ptr, W_ptr, OUT_ptr,
    max_value,
    C, H, Wd,
    BLOCK_SIZE: tl.constexpr,
):
    """
    X shape: (N, C, H, Wd) contiguous
    W shape: (C,)
    OUT shape: (N, C, H, Wd)
    Each program handles one (n, c) slice of length H*Wd.
    """
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    # offset for this (n, c) plane
    plane_start = pid_n * C * H * Wd + pid_c * H * Wd
    plane_len = H * Wd

    w_val = tl.load(W_ptr + pid_c)

    base = X_ptr + plane_start
    out_base = OUT_ptr + plane_start

    for start in tl.range(0, plane_len, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < plane_len
        x = tl.load(base + offs, mask=mask)
        # max with scalar
        x_clamped = tl.maximum(x, max_value)
        # PReLU: if x_clamped < 0 then w_val * x_clamped else x_clamped
        result = tl.where(x_clamped < 0, w_val * x_clamped, x_clamped)
        tl.store(out_base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super().__init__()
        self.channel_num = channel_num
        self.max_value = max_value
        # PReLU weight initialized to negative_slope, shape (channel_num,)
        self.prelu_weight = nn.Parameter(torch.full((channel_num,), float(negative_slope), dtype=torch.float32))

    def forward(self, x):
        N, C, H, Wd = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        plane_len = H * Wd
        BLOCK_SIZE = 1024
        # grid: (N, C) programs, each loops over H*Wd elements
        grid = (N, C)
        _max_prelu_kernel[grid](
            x, self.prelu_weight, out,
            self.max_value,
            C, H, Wd,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

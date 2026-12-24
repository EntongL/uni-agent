import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, Y,
                                   R_IN, C_IN,
                                   R_OUT, C_OUT,
                                   RPT,
                                   BLOCK_R: tl.constexpr,
                                   BLOCK_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_n = pid_n * BLOCK_C + tl.arange(0, BLOCK_C)

    m_mask = offs_m < R_OUT
    n_mask = offs_n < C_OUT

    src_row = offs_m // RPT
    src_mask = (src_row < R_IN) & m_mask

    mask2d = src_mask[:, None] & n_mask[None, :]

    x_ptrs = X + src_row[:, None] * C_IN + offs_n[None, :]
    vals = tl.load(x_ptrs, mask=mask2d, other=0.0)
    vals = tl.maximum(vals, 0.0)

    y_ptrs = Y + offs_m[:, None] * C_OUT + offs_n[None, :]
    tl.store(y_ptrs, vals, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        R_IN, C_IN = x.shape
        rpt = self.repeat_times
        R_OUT = R_IN * rpt
        C_OUT = C_IN

        y = torch.empty((R_OUT, C_OUT), device=dev, dtype=x.dtype)

        BLOCK_R = 32
        BLOCK_C = 64
        if C_IN <= 64:
            BLOCK_C = max(16, triton.next_power_of_2(C_IN))
        elif C_IN <= 128:
            BLOCK_C = 128
        elif C_IN <= 256:
            BLOCK_C = 256
        else:
            BLOCK_C = 512

        grid = (triton.cdiv(R_OUT, BLOCK_R), triton.cdiv(C_OUT, BLOCK_C))
        _repeat_interleave_relu_kernel[grid](
            x, y,
            R_IN, C_IN,
            R_OUT, C_OUT,
            rpt,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )
        return y

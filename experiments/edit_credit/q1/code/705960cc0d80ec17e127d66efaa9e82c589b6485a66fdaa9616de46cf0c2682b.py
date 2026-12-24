import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_interleave_kernel(
    x_ptr, out_ptr,
    R, C,
    BLOCK_OUT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_OUT

    out_rows = row_start + tl.arange(0, BLOCK_OUT)
    in_rows = out_rows // 2

    offs_c = tl.arange(0, BLOCK_C)
    row_mask = out_rows < R

    # load input rows with stride (gather), relu, write to out rows
    x_vals = tl.load(x_ptr + in_rows[:, None] * C + offs_c[None, :])
    x_vals = tl.maximum(x_vals, 0.0)
    tl.store(out_ptr + out_rows[:, None] * C + offs_c[None, :], x_vals)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        R, C = x.shape
        out = torch.empty((R * 2, C), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_OUT = 32
        grid = (triton.cdiv(R * 2, BLOCK_OUT),)
        _relu_interleave_kernel[grid](
            x, out, R, C,
            BLOCK_OUT=BLOCK_OUT, BLOCK_C=BLOCK_C,
        )
        return out

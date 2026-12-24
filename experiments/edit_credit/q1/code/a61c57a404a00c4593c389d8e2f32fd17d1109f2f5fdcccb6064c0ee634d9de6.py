import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    X, OUT,
    N,            # number of input rows
    C,            # columns per row
    REPEATS,      # repeat count (int)
    NAN_TO_NUM,   # replacement value for NaN (float)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = N * REPEATS * C
    mask = offs < total

    # out linear index -> (out_row, col)
    col = offs % C
    tmp = offs // C
    out_row = tmp % REPEATS
    in_row = tmp // REPEATS

    x = tl.load(X + in_row * C + col, mask=mask)
    x = tl.where(x != x, NAN_TO_NUM, x)
    tl.store(OUT + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        C = x.numel() // N
        R = self.repeats
        total = N * R * C
        out = torch.empty((N * R, C), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, N, C, R, self.nan_to_num, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

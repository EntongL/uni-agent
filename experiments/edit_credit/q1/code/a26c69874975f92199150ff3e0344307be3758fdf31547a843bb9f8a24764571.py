import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_std_kernel(X, Y, row_stride, in_features,
                     BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * BLOCK_ROWS
    rows = row0 + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols[None, :] < in_features
    x = tl.load(X + rows[:, None] * row_stride + cols[None, :], mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    s = tl.sum(xr, 1)
    s2 = tl.sum(xr * xr, 1)
    inv_n = 1.0 / in_features
    mean = s * inv_n
    var = s2 * inv_n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(Y + rows, std)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous()
        B, F = x2.shape
        y = torch.empty((B, 1), dtype=x2.dtype, device=x2.device)
        BLOCK_COLS = triton.next_power_of_2(F)
        BLOCK_ROWS = 1
        grid = (triton.cdiv(B, BLOCK_ROWS),)
        _relu_std_kernel[grid](x2, y, F, F,
                               BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLS=BLOCK_COLS)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X, ADDV, OUT,
                   ROWS, COLS, CMP,
                   BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    row0 = tl.program_id(0) * BLOCK_R
    col0 = tl.program_id(1) * BLOCK_C
    offs_r = row0 + tl.arange(0, BLOCK_R)
    offs_c = col0 + tl.arange(0, BLOCK_C)
    x_ptrs = X + offs_r[:, None] * COLS + offs_c[None, :]
    mask = (offs_r[:, None] < ROWS) & (offs_c[None, :] < COLS)
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    a_ptrs = ADDV + offs_c
    a = tl.load(a_ptrs, mask=offs_c < COLS, other=0.0)
    s = x + a[None, :]
    res = s >= CMP
    o_ptrs = OUT + offs_r[:, None] * COLS + offs_c[None, :]
    tl.store(o_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        x = x.contiguous()
        ROWS = x.shape[0]
        COLS = x.shape[1]
        out = torch.empty((ROWS, COLS), device=x.device, dtype=torch.bool)
        BLOCK_R = min(triton.next_power_of_2(ROWS), 64)
        BLOCK_C = min(triton.next_power_of_2(COLS), 64)
        grid = (triton.cdiv(ROWS, BLOCK_R), triton.cdiv(COLS, BLOCK_C))
        _add_ge_kernel[grid](x, self.addition_value, out,
                             ROWS, COLS, float(self.comparison_value),
                             BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sign_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    softmax = exp / tl.sum(exp, axis=0)
    result = tl.where(softmax > 0, 1.0, tl.where(softmax < 0, -1.0, 0.0))
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_sign_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out

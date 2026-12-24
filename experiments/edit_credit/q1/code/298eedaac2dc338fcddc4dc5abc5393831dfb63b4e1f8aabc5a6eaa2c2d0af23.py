import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(x_ptr, out_ptr, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_cols
    x = tl.load(x_ptr + row * num_cols + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    result = (s != 0) & (1.0 / s == 0)
    tl.store(out_ptr + row * num_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        num_rows, num_cols = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(num_cols)
        _softmax_isinf_kernel[(num_rows,)](x, out, num_cols, BLOCK=BLOCK)
        return out

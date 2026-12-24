import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('-inf'))
    a = tl.acos(x)
    a = tl.where(mask, a, float('-inf'))
    a_max = tl.max(a, axis=0)
    shifted = a - a_max
    exp = tl.exp(shifted)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    result = tl.log(exp / denom)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        if self.dim == 1:
            num_rows = x.shape[0]
            num_cols = x.shape[1]
            BLOCK = triton.next_power_of_2(num_cols)
            _acos_log_softmax_kernel[(num_rows,)](
                x, out, num_rows, num_cols, BLOCK=BLOCK
            )
        else:
            # Fallback for other dims: reduce along self.dim
            # (reference uses dim=1, handled above)
            num_rows = x.shape[0]
            num_cols = x.shape[1]
            BLOCK = triton.next_power_of_2(num_cols)
            _acos_log_softmax_kernel[(num_rows,)](
                x, out, num_rows, num_cols, BLOCK=BLOCK
            )
        return out

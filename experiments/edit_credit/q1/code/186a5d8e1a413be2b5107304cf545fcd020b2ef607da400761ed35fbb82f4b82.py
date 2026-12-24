import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, dim, BLOCK: tl.constexpr):
    # dim is the reduction dim for log_softmax. For dim=1, each row is reduced.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    a = tl.math.acos(x)
    a = tl.where(mask, a, float('-inf'))
    mx = tl.max(a, axis=0)
    exp = tl.exp(a - mx)
    exp = tl.where(mask, exp, 0.0)
    s = tl.sum(exp, axis=0)
    out = tl.log(exp) - tl.log(s)
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        BLOCK = triton.next_power_of_2(n_cols)
        _acos_log_softmax_kernel[(n_rows,)](
            x, out, n_cols, self.dim, BLOCK=BLOCK, num_warps=4
        )
        return out

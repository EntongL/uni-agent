import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(
    x_ptr,
    out_ptr,
    input_size,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    sh = x - x_max
    e = tl.exp(sh)
    se = tl.sum(e, axis=0)
    ls = sh - tl.log(se)
    t = tl.exp(ls) / se
    e2 = tl.exp(2.0 * ls)

    col0 = (t - 1.0) / (t + 1.0)
    col1 = 1.0 - 2.0 / (e2 + 1.0)
    col2 = (e2 - 1.0) / (e2 + 1.0)
    col3 = ls
    col4 = t
    col5 = x_max

    base = out_ptr
    tl.store(base + 0 * input_size + offs, col0, mask=mask)
    tl.store(base + 1 * input_size + offs, col1, mask=mask)
    tl.store(base + 2 * input_size + offs, col2, mask=mask)
    tl.store(base + 3 * input_size + offs, col3, mask=mask)
    tl.store(base + 4 * input_size + offs, col4, mask=mask)
    tl.store(base + 5 * input_size + offs, col5, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(6, self.input_size, dtype=x.dtype, device=x.device)
        _diag_kernel[(1,)](
            x,
            out,
            self.input_size,
            BLOCK=triton.next_power_of_2(self.input_size),
            num_warps=4,
        )
        return out

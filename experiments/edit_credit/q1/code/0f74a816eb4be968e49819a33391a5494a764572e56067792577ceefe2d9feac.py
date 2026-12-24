import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    # log_softmax along dim=1 (each row reduced)
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
    # clamp to (-1, 1) to keep acos in-domain and finite
    x = tl.minimum(tl.maximum(x, -0.999999), 0.999999)
    a = libdevice.acos(x)
    a = tl.where(mask, a, tl.full([BLOCK], -1e30, dtype=x.dtype))
    mx = tl.max(a, axis=0)
    exp = tl.exp(a - mx)
    exp = tl.where(mask, exp, tl.zeros([BLOCK], dtype=x.dtype))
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
            x, out, n_cols, BLOCK=BLOCK, num_warps=4
        )
        return out

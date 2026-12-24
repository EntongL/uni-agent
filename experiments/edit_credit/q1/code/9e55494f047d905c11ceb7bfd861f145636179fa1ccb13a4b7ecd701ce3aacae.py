import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    # log_softmax along dim=1 (each row reduced). n_cols is a power of 2 == BLOCK.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    # use 64-bit row offsets to avoid 32-bit index overflow
    row_off = row.to(tl.int64) * n_cols
    x = tl.load(x_ptr + row_off + cols)
    # clamp to (-1, 1) to keep acos in-domain and finite
    x = tl.minimum(tl.maximum(x, -0.999999), 0.999999)
    a = libdevice.acos(x).to(tl.float32)
    mx = tl.max(a, 0)
    exp = tl.exp(a - mx)
    s = tl.sum(exp, 0)
    out = tl.log(exp) - tl.log(s)
    tl.store(out_ptr + row_off + cols, out)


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

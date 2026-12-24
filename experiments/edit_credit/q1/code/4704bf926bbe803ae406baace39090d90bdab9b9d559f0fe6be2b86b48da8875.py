import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x = tl.clamp(x, 0.0, 1.0)

    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, 0)

    out = x - x_max - tl.log(s)
    tl.store(out_ptr + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.size(0)
        n_cols = x.numel() // batch_size
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _clamp_log_softmax_kernel[(batch_size,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out

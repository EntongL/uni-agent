import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(
    x_ptr,
    out_ptr,
    M,          # number of rows
    N,          # number of columns (row length, contiguous)
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    row_base = x_ptr + row * N

    # ---- load and clamp the whole row ----
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(row_base + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)

    # ---- log_softmax over the row (dim = 1) ----
    row_max = tl.max(x, 0)
    x_exp = tl.exp(x - row_max)
    sum_exp = tl.sum(x_exp, 0)
    out = x - row_max - tl.log(sum_exp)

    out_base = out_ptr + row * N
    tl.store(out_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B = x.size(0)
        N = x.numel() // B  # flattened row length == in_features
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(B,)](x, out, B, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

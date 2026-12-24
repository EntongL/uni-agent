import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr, M, N, clamp_val,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # each program handles one row of x (row length N along dim=1)
    row = tl.program_id(0)
    cols = tl.program_id(1)
    n_cols = tl.cdiv(N, BLOCK_N)

    # gather the full row in tiles to compute max and sum
    max_val = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in range(cols, n_cols, tl.num_programs(1)):
        col_off = c * BLOCK_N
        idx = col_off + tl.arange(0, BLOCK_N)
        mask = idx < N
        vals = tl.load(x_ptr + row * N + idx, mask=mask, other=float('-inf'))
        vals = tl.minimum(tl.maximum(vals, -clamp_val), clamp_val)
        max_val = tl.maximum(max_val, tl.max(vals))

    exp_sum = tl.zeros([1], dtype=tl.float32)
    for c in range(cols, n_cols, tl.num_programs(1)):
        col_off = c * BLOCK_N
        idx = col_off + tl.arange(0, BLOCK_N)
        mask = idx < N
        vals = tl.load(x_ptr + row * N + idx, mask=mask, other=float('-inf'))
        vals = tl.minimum(tl.maximum(vals, -clamp_val), clamp_val)
        exp_sum += tl.sum(tl.exp(vals - max_val))

    # write normalized row
    for c in range(cols, n_cols, tl.num_programs(1)):
        col_off = c * BLOCK_N
        idx = col_off + tl.arange(0, BLOCK_N)
        mask = idx < N
        vals = tl.load(x_ptr + row * N + idx, mask=mask, other=float('-inf'))
        vals = tl.minimum(tl.maximum(vals, -clamp_val), clamp_val)
        result = tl.exp(vals - max_val) / exp_sum
        tl.store(out_ptr + row * N + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        grid = (M, 1)
        _clamp_softmax_kernel[grid](
            x, out, M, N, self.clamp_val,
            BLOCK_M=1, BLOCK_N=N,
            num_warps=4,
        )
        return out

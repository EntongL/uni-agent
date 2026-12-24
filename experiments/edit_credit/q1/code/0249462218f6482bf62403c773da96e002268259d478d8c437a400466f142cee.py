import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_hardshrink_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                   M, N, K,
                                   lambd,
                                   BLOCK_M, BLOCK_N, BLOCK_K):
    row_start = tl.program_id(0)
    col_start = tl.program_id(1)
    block_rows = tl.arange(0, BLOCK_M)
    block_cols = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_type)
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + (row_start + block_rows)[:, None] * K + k_offsets[None, :]
        w_ptrs = w_ptr + (col_start + block_cols)[None, :] * K + k_offsets[:, None]
        x_block = tl.load(x_ptrs)
        w_block = tl.load(w_ptrs)
        acc += tl.dot(x_block, w_block)
    bias = tl.load(b_ptr + col_start + block_cols)
    acc += bias[None, :]
    # hardshrink
    acc = tl.where(tl.abs(acc) > lambd, acc, 0)
    # gelu (exact erf form)
    acc = 0.5 * acc * (1 + tl.erf(acc * 0.7071067811865476))
    out_ptrs = out_ptr + (row_start + block_rows)[:, None] * N + (col_start + block_cols)[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, lambda_hardshrink):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.lambda_hardshrink = lambda_hardshrink

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 16)
        BLOCK_K = 16
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_hardshrink_gelu_kernel[grid](x, self.linear.weight, self.linear.bias, out,
                                             M, N, K, self.lambda_hardshrink,
                                             BLOCK_M, BLOCK_N, BLOCK_K)
        return out

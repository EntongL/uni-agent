import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one row (one token) of the output tensor.
    pid_m = tl.program_id(0)
    row = pid_m * BLOCK_SIZE
    rows = row + tl.arange(0, BLOCK_SIZE)
    m_mask = rows < M
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_SIZE, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        k_offs = k + offs_k
        x_ptrs = x_ptr + rows[:, None] * K + k_offs[None, :]
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w_ptrs = w_ptr + k_offs[:, None] * N + offs_n[None, :]
        w_tile = tl.load(w_ptrs)
        acc = tl.dot(x_tile, w_tile, acc)

    # Add bias
    bias = tl.load(b_ptr + offs_n)
    acc = acc + bias[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)

    # Inclusive prefix sum along N (axis=1) within each row.
    # BLOCK_N is a power of two, so tl.cumsum works directly.
    acc = tl.cumsum(acc, axis=1)

    out_ptrs = out_ptr + rows[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M, K = x.shape
        N = weight.shape[0]
        x2d = x.contiguous()
        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BLOCK_SIZE = 16
        BLOCK_N = N  # N == 64, a power of two
        BLOCK_K = min(K, 64)

        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _relu_cumsum_kernel[grid](
            x2d, weight, bias, out,
            M, N, K,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_clamp_softmax(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_mask = (k_start + offs_k) < K
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.)
        w_ptrs = w_ptr + offs_n[None, :] * K + (k_start + offs_k)[:, None]
        w_tile = tl.load(w_ptrs, mask=k_mask[:, None], other=0.)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # clamp
    acc = tl.maximum(tl.minimum(acc, 1.0), -1.0)

    # softmax over N (axis=1)
    row_max = tl.max(acc, axis=1)
    acc = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(acc, axis=1)
    acc = acc / row_sum[:, None]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = 32

        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_clamp_softmax[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

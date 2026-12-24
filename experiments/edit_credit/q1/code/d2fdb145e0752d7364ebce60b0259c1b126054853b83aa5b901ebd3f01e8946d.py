import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_linear_clamp_softmax_kernel(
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

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + offs_k
        mask_k = k_offsets < K

        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + k_offsets[None, :], mask=x_mask)
        w_mask = mask_n[:, None] & mask_k[None, :]
        w_tile = tl.load(w_ptr + offs_n[:, None] * K + k_offsets[None, :], mask=w_mask)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    b_tile = tl.load(b_ptr + offs_n, mask=mask_n)
    acc += b_tile[None, :]

    acc = tl.clamp(acc, -1.0, 1.0)

    row_max = tl.max(acc, 1)
    acc_exp = tl.exp(acc - row_max[:, None])
    row_sum = tl.sum(acc_exp, 1)
    out = acc_exp / row_sum[:, None]

    out_mask = mask_m[:, None] & mask_n[None, :]
    out_offsets = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + out_offsets, out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_size

        w = self.linear.weight
        b = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_linear_clamp_softmax_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

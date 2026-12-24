import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_addmm_kernel(
    x_ptr,          # (M, K) input, exp applied
    w_ptr,          # (K, N) weight
    bias_ptr,       # (N,)
    out_ptr,        # (M, N)
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        cur_k = offs_k
        mask_k = cur_k < K
        # x tile: (BLOCK_M, BLOCK_K)
        x_ptrs = x_ptr + (offs_m[:, None] * K) + cur_k[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        x_tile = tl.exp(x_tile)
        # w tile: (BLOCK_K, BLOCK_N)
        w_ptrs = w_ptr + cur_k[:, None] * N + offs_n[None, :]
        w_mask = mask_k[:, None] & mask_n[None, :]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, w_tile)

    # add bias
    bias_ptrs = bias_ptr + offs_n
    bias_mask = mask_n
    bias_tile = tl.load(bias_ptrs, mask=bias_mask, other=0.0)
    acc += bias_tile[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.weight.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = min(triton.next_power_of_2(N), 32)
        BLOCK_K = min(triton.next_power_of_2(K), 32)
        # tl.dot requires dims >= 16
        BLOCK_M = max(BLOCK_M, 16)
        BLOCK_N = max(BLOCK_N, 16)
        BLOCK_K = max(BLOCK_K, 16)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _exp_addmm_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

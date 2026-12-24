import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    result = tl.math.tanh(result)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sort_rows_kernel(
    out_ptr, sorted_ptr,
    M, N,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    NUM_CHUNKS: tl.constexpr = N // CHUNK
    # Load as (NUM_CHUNKS, CHUNK)
    c_ids = tl.arange(0, NUM_CHUNKS)
    e_ids = tl.arange(0, CHUNK)
    vals = tl.load(out_ptr + row * N + c_ids[:, None] * CHUNK + e_ids[None, :])

    # Sort each chunk of CHUNK elements using tl.sort
    # tl.sort works on the last axis for 2D tensors? No, it flattens.
    # We need to sort each row independently.
    # Approach: loop over chunks, sort each one
    # But we can't index into a tensor in Triton easily.
    # Alternative: use tl.sort on the full flattened array but with CHUNK=64
    # and do a multi-pass approach.

    # Actually, let's just do selection sort but vectorized differently.
    # Load flat
    flat = tl.reshape(vals, (N,))
    pos = tl.arange(0, N)

    # Selection sort
    for i in range(N):
        active = pos >= i
        masked = tl.where(active, flat, float('inf'))
        min_val = tl.min(masked)
        tl.store(sorted_ptr + row * N + i, min_val)
        min_pos = tl.min(tl.where((flat == min_val) & active, pos, N))
        flat = tl.where(pos == min_pos, float('inf'), flat)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        w = self.linear.weight
        b = self.linear.bias

        intermediate = torch.empty((M, N), device=x.device, dtype=torch.float32)
        sorted_out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M * ((N + BLOCK_N - 1) // BLOCK_N),)
        _linear_tanh_kernel[grid](
            x, w, b, intermediate,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )

        _sort_rows_kernel[(M,)](
            intermediate, sorted_out,
            M, N,
            CHUNK=64,
            num_warps=8,
        )

        return sorted_out.to(x.dtype)

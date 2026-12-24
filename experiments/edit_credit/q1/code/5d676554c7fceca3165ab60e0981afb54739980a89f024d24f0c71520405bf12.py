import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                           in_features, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                           BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < N
    n_mask = offs_n < N

    # Compute full linear output: output[m, n] = sum_k sin(x[m, k]) * weight[n, k] + bias[n]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < in_features
        x_row = tl.load(x_ptr + offs_m[:, None] * N + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_row = tl.sin(x_row)
        w_row = tl.load(weight_ptr + offs_n[:, None] * N + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_row, tl.trans(w_row))

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # Apply GLU: out[m, n] = acc[m, n] * sigmoid(acc[m, n + half_n]) for n in [0, half_n)
    # Since BLOCK_N == N == 128, half_n = 64
    # We need to split acc into first half and second half
    # acc is (BLOCK_M, BLOCK_N) = (64, 128)
    # First half: columns 0-63, Second half: columns 64-127
    # We can use a reshape/split approach or compute via masking

    # Since BLOCK_N = 128 and half_n = 64, we can split the arange
    # offs_n_first = 0..63, offs_n_second = 64..127
    # But we already have acc computed. We need to extract halves.
    # Trick: use tl.where with a mask to zero out unwanted parts, then multiply

    # Actually, the simplest approach for a single kernel:
    # Compute the full NxN linear, then for the output (which is N x N/2),
    # out[m, j] = acc[m, j] * sigmoid(acc[m, j + N/2])
    # We can reload acc from a temp buffer, but that requires 2 kernels.
    # Instead, since we have acc in registers as (BLOCK_M, BLOCK_N),
    # and BLOCK_N = N = 128, we can split it.

    # Use reshape: acc is (64, 128), reshape to (64, 2, 64), then split
    # Triton doesn't support reshape directly, but we can use a different approach.

    # Alternative: compute two separate dots - one for first half outputs, one for second half
    # This avoids needing to split acc in registers.

    # Let me restructure: compute acc_first (BLOCK_M, half_n) and acc_second (BLOCK_M, half_n)
    # then out = acc_first * sigmoid(acc_second)

    # Actually, let's just do it differently. Since N=128 is small,
    # let's compute the full acc and then use a second set of loads for GLU.
    # But that's essentially 2 kernels in 1.

    # Best approach: restructure the kernel to compute both halves separately.
    # For the first half of outputs (cols 0-63):
    #   out_first[m, j] = sum_k sin(x[m,k]) * weight[j, k] + bias[j]
    # For the second half (cols 64-127):
    #   out_second[m, j] = sum_k sin(x[m,k]) * weight[j+64, k] + bias[j+64]
    # Then: result[m, j] = out_first[m, j] * sigmoid(out_second[m, j])

    # Let me redo this properly with two accumulators
    half_n = N // 2
    offs_n_first = tl.arange(0, BLOCK_N // 2)
    offs_n_second = half_n + tl.arange(0, BLOCK_N // 2)

    acc_first = tl.zeros((BLOCK_M, BLOCK_N // 2), dtype=x_ptr.dtype.element_ty)
    acc_second = tl.zeros((BLOCK_M, BLOCK_N // 2), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < in_features
        x_row = tl.load(x_ptr + offs_m[:, None] * N + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_row = tl.sin(x_row)
        # weight[first_half_n, k] -> (BLOCK_N//2, BLOCK_K)
        w_first = tl.load(weight_ptr + offs_n_first[:, None] * N + offs_k[None, :],
                          mask=k_mask[None, :], other=0.0)
        # weight[second_half_n, k] -> (BLOCK_N//2, BLOCK_K)
        w_second = tl.load(weight_ptr + offs_n_second[:, None] * N + offs_k[None, :],
                           mask=k_mask[None, :], other=0.0)
        acc_first += tl.dot(x_row, tl.trans(w_first))
        acc_second += tl.dot(x_row, tl.trans(w_second))

    bias_first = tl.load(bias_ptr + offs_n_first)
    bias_second = tl.load(bias_ptr + offs_n_second)
    acc_first += bias_first[None, :]
    acc_second += bias_second[None, :]

    # GLU: result = acc_first * sigmoid(acc_second)
    result = acc_first * tl.sigmoid(acc_second)

    # Store result: (BLOCK_M, half_n)
    tl.store(out_ptr + offs_m[:, None] * half_n + offs_n_first[None, :],
             result, mask=m_mask[:, None],
             )


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.N = in_features
        self.half_n = in_features // 2
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        weight = self.dense.weight
        bias = self.dense.bias
        N = self.N
        half_n = self.half_n
        rows = x.shape[0]

        out = torch.empty((rows, half_n), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 128
        BLOCK_K = 64

        grid_m = (rows + BLOCK_M - 1) // BLOCK_M
        grid_n = (N + BLOCK_N - 1) // BLOCK_N

        _sin_linear_glu_kernel[(grid_m * grid_n,)](
            x, weight, bias, out,
            self.in_features, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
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

    # out[offs_m, offs_n] = sum_k sin(x[offs_m, k]) * weight[k, offs_n] + bias[offs_n]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < in_features
        # x row: (BLOCK_M, BLOCK_K)
        x_row = tl.load(x_ptr + offs_m[:, None] * N + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_row = tl.sin(x_row)
        # weight col: (BLOCK_K, BLOCK_N)
        w_col = tl.load(weight_ptr + offs_k[:, None] * N + offs_n[None, :],
                        mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x_row, w_col)

    # add bias
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # store full linear output
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
             acc, mask=m_mask[:, None] & n_mask[None, :],
             )


@triton.jit
def _glu_kernel(linear_out_ptr, out_ptr, N, half_n,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < N
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < half_n

    first = tl.load(linear_out_ptr + offs_m[:, None] * N + offs_n[None, :],
                    mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    second = tl.load(linear_out_ptr + offs_m[:, None] * N + (offs_n + half_n)[None, :],
                     mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    result = first * tl.sigmoid(second)
    tl.store(out_ptr + offs_m[:, None] * half_n + offs_n[None, :],
             result, mask=m_mask[:, None] & n_mask[None, :],
             )


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.N = in_features
        self.half_n = in_features // 2

    def forward(self, x):
        weight = self.dense.weight
        bias = self.dense.bias
        N = self.N
        half_n = self.half_n
        rows = x.shape[0]

        linear_out = torch.empty((rows, N), device=x.device, dtype=x.dtype)
        out = torch.empty((rows, half_n), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 128
        BLOCK_K = 64

        grid_m = (rows + BLOCK_M - 1) // BLOCK_M
        grid_n = (N + BLOCK_N - 1) // BLOCK_N
        grid = (grid_m * grid_n,)

        _sin_linear_kernel[(grid,)](
            x, weight, bias, linear_out,
            self.in_features, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        glu_grid = ((rows + BLOCK_M - 1) // BLOCK_M,)
        _glu_kernel[(glu_grid,)](
            linear_out, out, N, half_n,
            BLOCK_M=BLOCK_M, BLOCK_N=half_n,
        )

        return out

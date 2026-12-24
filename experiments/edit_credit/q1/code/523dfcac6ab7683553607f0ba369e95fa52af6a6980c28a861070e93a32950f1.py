import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linear_kernel(
    x1_ptr, x2_ptr, w_ptr, b_ptr, out_ptr,
    dim1, dim2, out_features,
    N,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program computes a BLOCK_M x BLOCK_N tile of the output.
    # combined_grid[m, 0] = x1[m // dim2]
    # combined_grid[m, 1] = x2[m % dim2]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < N
    mask_n = offs_n < out_features

    a1 = tl.load(x1_ptr + offs_m // dim2, mask=mask_m, other=0.0)
    a2 = tl.load(x2_ptr + offs_m % dim2, mask=mask_m, other=0.0)

    # weight is (out_features, in_features=2); combined is (N, 2).
    # out[m, n] = sum_j combined[m, j] * weight[n, j]
    w0 = tl.load(w_ptr + offs_n * 2 + 0, mask=mask_n, other=0.0)
    w1 = tl.load(w_ptr + offs_n * 2 + 1, mask=mask_n, other=0.0)

    acc = a1[:, None] * w0[None, :] + a2[:, None] * w1[None, :]

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)

    def forward(self, x1, x2):
        dim1 = x1.shape[0]
        dim2 = x2.shape[0]
        N = dim1 * dim2
        out_features = self.out_features

        out = torch.empty((N, out_features), device=x1.device, dtype=x1.dtype)

        w = self.linear.weight
        b = self.linear.bias

        BLOCK_M = 32
        BLOCK_N = 16
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(out_features, BLOCK_N))

        _meshgrid_linear_kernel[grid](
            x1, x2, w, b, out,
            dim1, dim2, out_features,
            N,
            HAS_BIAS=self.bias_bool,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out

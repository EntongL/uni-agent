import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_cat_linear_kernel(
    x1_ptr,
    x2_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    dim1,
    dim2,
    out_features,
    has_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < (dim1 * dim2)
    n_mask = offs_n < out_features

    i = offs_m // dim2
    j = offs_m % dim2

    a = tl.load(x1_ptr + i, mask=m_mask, other=0.0)
    b = tl.load(x2_ptr + j, mask=m_mask, other=0.0)

    w = tl.load(weight_ptr + offs_n[:, None] * 2 + 0,
                mask=n_mask[:, None], other=0.0)
    w2 = tl.load(weight_ptr + offs_n[:, None] * 2 + 1,
                 mask=n_mask[:, None], other=0.0)

    acc = a[:, None] * w[None, :] + b[:, None] * w2[None, :]

    if has_bias:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)
        self.out_features = out_features
        self.in_features = in_features
        self.has_bias = bool(bias_bool)

    def forward(self, x1, x2):
        dim1 = x1.shape[0]
        dim2 = x2.shape[0]
        M = dim1 * dim2
        N = self.out_features

        out = torch.empty((M, N), device=x1.device, dtype=x1.dtype)

        BLOCK_M = 64
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _meshgrid_cat_linear_kernel[grid](
            x1,
            x2,
            self.linear.weight,
            self.linear.bias if self.has_bias else self.linear.weight,
            out,
            dim1,
            dim2,
            N,
            self.has_bias,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out

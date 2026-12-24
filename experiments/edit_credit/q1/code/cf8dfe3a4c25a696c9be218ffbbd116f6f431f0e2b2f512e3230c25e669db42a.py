import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_repeat_interleave_kernel(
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
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        a = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K]
        b = tl.load(w_ptr + (offs_n[:, None] * K) + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    result = acc.to(x_ptr.dtype.element_ty)

    # repeat_interleave along dim 0 by 2:
    # out[2*i] = result[i], out[2*i+1] = result[i]
    out_row0 = 2 * offs_m
    out_row1 = 2 * offs_m + 1
    tl.store(out_ptr + (out_row0[:, None] * N) + offs_n[None, :],
             result, mask=m_mask[:, None] & n_mask[None, :])
    tl.store(out_ptr + (out_row1[:, None] * N) + offs_n[None, :],
             result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M * 2, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_repeat_interleave_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

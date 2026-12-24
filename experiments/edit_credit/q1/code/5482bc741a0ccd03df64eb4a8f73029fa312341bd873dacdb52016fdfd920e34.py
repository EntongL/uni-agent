import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    pid_n = pid // num_m
    pid_m = pid % num_m

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_mask = n_off < N
    m_mask = m_off < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k_start in range(0, M, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < M
        # x is (N, M) row-major: x[n, k]
        a = tl.load(x_ptr + n_off[:, None] * M + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        # w is (M, N) row-major: w[k, n]
        b = tl.load(w_ptr + k_off[:, None] * N + n_off[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + n_off, mask=n_mask, other=0.0)
        acc += bias[:, None]

    out_off = n_off[:, None] * M + m_off[None, :]
    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty),
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.linear.weight
        bias = self.linear.bias if self.has_bias else None
        N, M = weight.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_N = 64
        BLOCK_M = 64
        BLOCK_K = 64
        grid = (tl.cdiv(N, BLOCK_N) * tl.cdiv(M, BLOCK_M),)

        _flatten_linear_kernel[grid](
            x, weight, bias, out,
            N, M,
            BLOCK_N=BLOCK_N,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
        )
        return out

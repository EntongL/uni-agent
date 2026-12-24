import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    K, N,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # x: (B, K) row-major, w: (N, K) row-major, out: (B, N) row-major
    # out[b, n] = sum_k x[b, k] * w[n, k] + bias[n]
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_b = pid // num_n
    pid_n = pid % num_n

    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_off = pid_b * BLOCK_M + tl.arange(0, BLOCK_M)
    n_mask = n_off < N
    m_mask = m_off < K

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        # x[b, k] -> (BLOCK_M, BLOCK_K)
        a = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w[n, k] loaded as (BLOCK_K, BLOCK_N): w[k, n] indexing via n,k
        b = tl.load(w_ptr + n_off[None, :] * K + k_off[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + n_off, mask=n_mask, other=0.0)
        acc += bias[:, None]

    out_off = m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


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
        N, K = weight.shape
        B = x.shape[0]
        x_flat = x.reshape(B, K)
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        BLOCK_M = 32
        BLOCK_K = 32
        grid = (B * ((N + BLOCK_N - 1) // BLOCK_N),)

        _flatten_linear_kernel[grid](
            x_flat, weight, bias, out,
            K, N,
            BLOCK_N=BLOCK_N,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
        )
        return out

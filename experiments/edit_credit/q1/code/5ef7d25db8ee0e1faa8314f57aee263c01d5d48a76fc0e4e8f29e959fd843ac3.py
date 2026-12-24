import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, M,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k_start in range(0, N, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < N
        # x_flat is (N,) : x_flat[k]
        a = tl.load(x_ptr + k_off, mask=k_mask, other=0.0)
        # w is (N, M) row-major: w[k, m]
        b = tl.load(w_ptr + k_off[:, None] * M + m_off[None, :],
                    mask=k_mask[:, None] & m_mask[None, :], other=0.0)
        acc += tl.sum(a[:, None] * b, axis=0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + m_off, mask=m_mask, other=0.0)
        acc += bias

    tl.store(out_ptr + m_off, acc.to(out_ptr.dtype.element_ty), mask=m_mask)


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
        x_flat = x.reshape(-1)
        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_K = 64
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)

        _flatten_linear_kernel[grid](
            x_flat, weight, bias, out,
            N, M,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
        )
        return out

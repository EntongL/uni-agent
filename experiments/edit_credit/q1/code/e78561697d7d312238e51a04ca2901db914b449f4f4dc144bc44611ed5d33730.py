import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    K, N,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # x_flat: (K,), w: (N, K) row-major, out: (N,)
    # out[n] = sum_k x_flat[k] * w[n, k] + bias[n]
    pid_n = tl.program_id(0)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        a = tl.load(x_ptr + k_off, mask=k_mask, other=0.0)
        # w[n, k] -> (BLOCK_N, BLOCK_K)
        b = tl.load(w_ptr + n_off[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(a[None, :] * b, axis=1)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + n_off, mask=n_mask, other=0.0)
        acc += bias

    tl.store(out_ptr + n_off, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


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
        x_flat = x.reshape(-1)
        out = torch.empty((N,), device=x.device, dtype=x.dtype)

        BLOCK_N = 32
        BLOCK_K = 64
        grid = ((N + BLOCK_N - 1) // BLOCK_N,)

        _flatten_linear_kernel[grid](
            x_flat, weight, bias, out,
            K, N,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            HAS_BIAS=self.has_bias,
        )
        return out

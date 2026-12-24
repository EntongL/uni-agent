import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_lrelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                              M, N, K,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for kk in range(0, K, BLOCK_K):
        rk = kk + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                         mask=rm_mask[:, None], other=0.)
        # W is (N, K), we want x (M,K) @ W^T (K,N)
        w_tile = tl.load(w_ptr + rn[None, :] * K + rk[:, None],
                         mask=rn_mask[None, :], other=0.)
        acc += tl.dot(x_tile, w_tile)

    # bias
    bias = tl.load(b_ptr + rn, mask=rn_mask, other=0.)
    acc += bias[None, :]

    # mish: x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    softplus = tl.log(1. + tl.exp(acc))
    acc_mish = acc * tl.math.tanh(softplus)

    # leaky_relu with negative_slope=0.01
    lrelu = tl.where(acc_mish >= 0, acc_mish, 0.01 * acc_mish)

    out_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], lrelu, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight  # (N, K)
        b = self.linear.bias    # (N,)
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_mish_lrelu_kernel[grid](x, w, b, out, M, N, K,
                                        BLOCK_M, BLOCK_N, BLOCK_K)
        return out

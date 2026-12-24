import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_kernel(X, W, OUT,
                        M, N, K,
                        BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None, None] * (N * K) + offs_n[None, :, None] * K + offs_k[None, None, :]
    mask = (offs_m[:, None, None] < M) & (offs_n[None, :, None] < N) & (offs_k[None, None, :] < K)

    x = tl.load(x_ptrs, mask=mask)

    # PReLU weight: shape (N,), broadcast over M and K
    w_ptrs = W + offs_n
    w_mask = offs_n < N
    w = tl.load(w_ptrs, mask=w_mask)  # shape (BLOCK_N,)

    # PReLU: x if x > 0 else w[f] * x
    # w shape (BLOCK_N,) -> (1, BLOCK_N, 1) for broadcasting
    w_bcast = w[None, :, None]
    prelu = tl.where(x > 0, x, w_bcast * x)

    # ReLU6: min(max(prelu, 0), 6)
    relu6 = tl.minimum(tl.maximum(prelu, 0.0), 6.0)

    out_ptrs = OUT + offs_m[:, None, None] * (N * K) + offs_n[None, :, None] * K + offs_k[None, None, :]
    tl.store(out_ptrs, relu6, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.num_features = num_features
        self.slope_init = slope_init
        # Initialize PReLU weight like nn.PReLU does
        self.weight = nn.Parameter(torch.full((num_features,), slope_init, dtype=torch.float32))

    def forward(self, x):
        M, N, K = x.shape
        x_2d = x.contiguous()
        out = torch.empty_like(x_2d)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _prelu_relu6_kernel[grid](
            x_2d, self.weight, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out

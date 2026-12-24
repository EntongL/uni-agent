import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # torch F.selu defaults
    alpha = 1.0
    scale = 1.0507009873554804934193349852946

    row = tl.program_id(0)

    x_base = X_ptr + row * K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_base + offs_k)                      # (BLOCK_K,)
        for n0 in range(0, N, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            # W is (N, K) contiguous; weight[n, k]
            w = tl.load(W_ptr + offs_n[:, None] * K + offs_k[None, :])  # (BLOCK_N, BLOCK_K)
            acc += tl.sum(w * x[None, :], axis=1)         # (BLOCK_N,)

    b = tl.load(B_ptr + tl.arange(0, BLOCK_N))
    acc += b

    # selu
    acc = tl.where(acc > 0.0, scale * acc, alpha * (tl.exp(acc) - 1.0))

    out = tl.sum(acc) / N
    tl.store(OUT_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        x = x.contiguous()
        W = self.linear.weight
        B = self.linear.bias
        out = torch.empty(M, device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (M,)
        _selu_linear_mean_kernel[grid](
            x, W, B, out,
            N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

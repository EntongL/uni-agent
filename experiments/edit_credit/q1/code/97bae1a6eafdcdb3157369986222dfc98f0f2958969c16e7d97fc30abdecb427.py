import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes one output row (one of M rows), all N outputs.
    row = tl.program_id(0)
    if row >= M:
        return

    # Accumulate y = x @ W^T + b  -> shape [N]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    # x row: [K], W: [N, K] (linear weight is [out, in])
    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_off < K
        x_vec = tl.load(x_ptr + row * K + k_off, mask=k_mask, other=0.0)
        # load W tile [BLOCK_N, BLOCK_K]
        n_off = tl.arange(0, BLOCK_N)
        w_tile = tl.load(w_ptr + n_off[:, None] * K + k_off[None, :],
                         mask=k_mask[None, :], other=0.0)
        acc += tl.sum(w_tile * x_vec[None, :], axis=1)

    n_off = tl.arange(0, BLOCK_N)
    bias = tl.load(b_ptr + n_off)
    y = acc + bias

    # selu
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    y = tl.where(y > 0, y, alpha * tl.exp(y) - alpha)
    y = scale * y

    result = tl.sum(y) / N
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BLOCK_N = 256
        BLOCK_K = 64
        grid = (M,)
        _selu_linear_mean_kernel[grid](
            x, weight, bias, out,
            M, N, K,
            BLOCK_M=1,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

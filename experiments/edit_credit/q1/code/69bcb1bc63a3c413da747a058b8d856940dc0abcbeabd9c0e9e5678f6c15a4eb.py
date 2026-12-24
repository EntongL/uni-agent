import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_linear_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < batch

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n = tl.arange(0, BLOCK_N)
    n_mask = n < out_features
    for k_start in range(0, in_features, BLOCK_K):
        k = k_start + tl.arange(0, BLOCK_K)
        k_mask = k < in_features
        # x is (batch, in_features), row-major
        x_tile = tl.load(x_ptr + rows[:, None] * in_features + k[None, :],
                         mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        # w is (out_features, in_features), row-major
        w_tile = tl.load(w_ptr + n[:, None] * in_features + k[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    y = tl.where(acc > 0, scale * acc, alpha * scale * tl.exp(acc) - alpha)

    y = tl.where(n_mask[None, :], y, 0.0)
    result = tl.sum(y, axis=1) / out_features

    tl.store(out_ptr + rows, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        batch = x.shape[0]
        out = torch.empty(batch, device=x.device, dtype=torch.float32)

        BLOCK_M = 32
        BLOCK_N = 256
        BLOCK_K = 64
        grid = ((batch + BLOCK_M - 1) // BLOCK_M,)
        _selu_linear_mean_kernel[grid](
            x, w, b, out,
            batch, self.in_features, self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

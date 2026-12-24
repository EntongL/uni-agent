import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one row of the output (one of M rows).
    row = tl.program_id(0)
    if row >= M:
        return

    # Accumulator for the dot product row: shape [BLOCK_N]
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    # w is stored as [N, K] (out_features, in_features) for nn.Linear
    # y = x @ w^T + b  ->  y[row, n] = sum_k x[row, k] * w[n, k]
    for k0 in range(0, K, BLOCK_K):
        # x tile: [BLOCK_K]
        xk = k0 + tl.arange(0, BLOCK_K)
        x_mask = xk < K
        x_val = tl.load(x_ptr + row * K + xk, mask=x_mask, other=0.0)
        # w tile: [BLOCK_N, BLOCK_K]
        n_idx = tl.arange(0, BLOCK_N)
        w_val = tl.load(w_ptr + n_idx[:, None] * K + xk[None, :],
                        mask=x_mask[None, :], other=0.0)
        acc += tl.sum(w_val * x_val[None, :], axis=1)

    # bias
    n_idx = tl.arange(0, BLOCK_N)
    b_val = tl.load(b_ptr + n_idx)
    acc += b_val

    # argmax over N
    max_val = tl.max(acc)
    max_idx = tl.argmax(acc, axis=0)
    tl.store(out_ptr + row, max_idx)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Match reference: nn.Linear(in_features, out_features)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M,), device=x.device, dtype=torch.int64)

        w = self.linear.weight  # [N, K]
        b = self.linear.bias    # [N]

        BLOCK_N = N
        BLOCK_K = 32

        grid = (M,)
        _linear_argmax_kernel[grid](
            x, w, b, out,
            M, N, K,
            BLOCK_M=1,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

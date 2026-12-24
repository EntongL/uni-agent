import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    K, N, M,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    row_start = pid_m * BLOCK_M
    row_off = row_start + tl.arange(0, BLOCK_M)
    row_mask = row_off < M

    col_start = pid_n * BLOCK_N
    col_off = col_start + tl.arange(0, BLOCK_N)
    col_mask = col_off < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        # x is (M, K): row-major, stride K
        x_tile = tl.load(
            x_ptr + row_off[:, None] * K + k_off[None, :],
            mask=row_mask[:, None], other=0.0,
        )
        # w is (N, K) for nn.Linear: out = x @ W^T + b
        # we need w[col, k] -> load (BLOCK_N, BLOCK_K) then trans
        w_tile = tl.load(
            w_ptr + col_off[:, None] * K + k_off[None, :],
            mask=col_mask[:, None], other=0.0,
        )
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + col_off, mask=col_mask, other=0.0)
    acc += bias[None, :]

    result = tl.sigmoid(tl.sigmoid(acc))

    tl.store(
        out_ptr + row_off[:, None] * N + col_off[None, :],
        result,
        mask=row_mask[:, None] & col_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (((M + BLOCK_M - 1) // BLOCK_M) * ((N + BLOCK_N - 1) // BLOCK_N),)
        _linear_sigmoid_sigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            K, N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # weight is [N, K] (out_features, in_features); we need [BLOCK_K, BLOCK_N]
        b = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # SiLU
    result = acc * tl.sigmoid(acc)

    # row-wise max over N (out_features)
    row_max = tl.max(result, axis=1)

    # store only the column where this pid_n owns the reduction output.
    # We store the row max into out for each row, but only one pid_n should write.
    # Simpler: each pid_n writes its own slice; but we need max over full N.
    # Since N is small (64) and BLOCK_N covers it, do the max within the block.
    tl.store(out_ptr + offs_m, row_max, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_silu_max_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

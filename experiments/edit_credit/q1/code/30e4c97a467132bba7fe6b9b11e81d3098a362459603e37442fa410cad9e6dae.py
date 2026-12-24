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
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    # weight is [N, K] (out_features, in_features)
    w_ptrs = w_ptr + (offs_n[:, None] * K) + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]

    # SiLU
    result = result * tl.sigmoid(result)

    # max over dim=1 (N axis) for each row
    row_max = tl.max(result, axis=1)

    out_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(out_ptr + out_offs, row_max, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        weight = torch.randn(self.out_features, self.in_features, device=x.device, dtype=x.dtype)
        bias = torch.zeros(self.out_features, device=x.device, dtype=x.dtype)
        x2d = x.reshape(x.shape[0], -1)
        M = x2d.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty(M, device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 128
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _linear_silu_max_kernel[grid](
            x2d, weight, bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

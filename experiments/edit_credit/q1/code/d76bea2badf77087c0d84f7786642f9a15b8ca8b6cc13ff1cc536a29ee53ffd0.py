import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batched_gemv_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N,  # in_features
    M,  # out_features
    BLK_M: tl.constexpr,
    BLK_N: tl.constexpr,
    LAMBDA: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m_tiles = tl.cdiv(M, BLK_M)
    batch_idx = pid // num_m_tiles
    pid_m = pid % num_m_tiles

    m_off = pid_m * BLK_M + tl.arange(0, BLK_M)
    m_mask = m_off < M

    # Accumulate over n tiles
    acc = tl.zeros((BLK_M,), dtype=tl.float32)

    for n_start in range(0, N, BLK_N):
        n_off = n_start + tl.arange(0, BLK_N)
        n_mask = n_off < N
        # x is [batch, N], load x[batch_idx, n_off]
        x_val = tl.load(x_ptr + batch_idx * N + n_off, mask=n_mask, other=0.0)  # [BLK_N]
        # W is [M, N], load W[m_off, n_off]
        w_mask = m_mask[:, None] & n_mask[None, :]
        w_val = tl.load(w_ptr + m_off[:, None] * N + n_off[None, :], mask=w_mask, other=0.0)  # [BLK_M, BLK_N]
        acc += tl.sum(w_val * x_val[None, :], axis=1)

    # add bias
    b_val = tl.load(b_ptr + m_off, mask=m_mask, other=0.0)
    result = acc + b_val

    # elu: x if x > 0 else lambda * (exp(x) - 1)
    result = tl.where(result > 0, result, LAMBDA * tl.exp(result) - LAMBDA)

    # hardshrink: x if |x| > lambda else 0
    result = tl.where(tl.abs(result) > LAMBDA, result, 0.0)

    tl.store(out_ptr + batch_idx * M + m_off, result, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty((batch_size, self.out_features), device=x.device, dtype=x.dtype)

        BLK_M = 64
        BLK_N = 256
        LAMBDA = 0.5

        num_m_tiles = (self.out_features + BLK_M - 1) // BLK_M
        grid = (batch_size * num_m_tiles,)

        _batched_gemv_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLK_M=BLK_M,
            BLK_N=BLK_N,
            LAMBDA=LAMBDA,
        )
        return out

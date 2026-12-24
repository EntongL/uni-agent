import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr,
    out_ptr,
    B,          # batch size
    N,          # channel dim (topk is applied along this axis)
    S,          # flattened spatial size (D2 * D3)
    K,          # number of top values to keep
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x is laid out as [B, N, S].  For each (b, s) position we select the
    # top-K values along the N axis (torch.topk semantics: descending, ties
    # resolved by lowest index).  gather(x, 1, indices) equals those top-K
    # values, so only the values are needed.
    #
    # out is laid out as [B, K, S] == [B, K, D2, D3] (contiguous).
    pid = tl.program_id(0)          # index over (b, s) in row-major order
    b = pid // S
    s = pid % S

    n_off = tl.arange(0, BLOCK_N)
    mask = n_off < N
    base = b * (N * S) + s
    x_vals = tl.load(x_ptr + base + n_off * S, mask=mask, other=float("-inf"))

    for k in tl.static_range(BLOCK_K):
        m = tl.max(x_vals)
        eq = x_vals == m
        first_idx = tl.min(tl.where(eq, n_off, BLOCK_N))
        consume = eq & (n_off == first_idx)
        # hardswish(y) = clamp(y * (y + 3) / 6, 0, 1)
        y = m * (m + 3.0) / 6.0
        y = tl.maximum(y, 0.0)
        y = tl.minimum(y, 1.0)
        tl.store(out_ptr + (b * K + k) * S + s, y)
        x_vals = tl.where(consume, float("-inf"), x_vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        B, N, D2, D3 = x.shape
        K = self.topk_k
        S = D2 * D3
        x3 = x.reshape(B, N, S)
        out = torch.empty((B, K, S), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)

        _topk_gather_hardswish_kernel[(B * S,)](
            x3, out, B, N, S, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out.reshape(B, K, D2, D3)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr,
    out_ptr,
    N,          # number of channels (dim 1)
    S,          # spatial size per channel (dim2 * dim3)
    K,          # topk_k
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one (batch, channel) pair.
    # x layout: [B, N, S] (contiguous last two dims folded into S).
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = x_ptr + pid_b * N * S + pid_c * S

    s_off = tl.arange(0, BLOCK_S)
    k_off = tl.arange(0, BLOCK_K)

    x_vals = tl.load(base + s_off, mask=s_off < S, other=float("-inf"))

    # Iteratively select the top-K values.  gather(x, 1, topk_indices) is
    # exactly the set of top-K values, so we only need the values, not the
    # indices.  Ties are resolved by consuming the smallest index first to
    # stay deterministic.
    for k in tl.static_range(BLOCK_K):
        is_last = (k == BLOCK_K - 1)
        m = tl.max(x_vals)
        eq = x_vals == m
        idx_eq = tl.where(eq, s_off, S)        # large sentinel for non-matches
        first_idx = tl.min(idx_eq)             # smallest index among matches
        consume = eq & (s_off == first_idx)
        # apply hardswish to the selected value and store at [b, c, k]
        y = m * (m + 3.0) / 6.0
        y = tl.maximum(y, 0.0)
        y = tl.minimum(y, 1.0)
        tl.store(out_ptr + (pid_b * N + pid_c) * BLOCK_K + k, y)
        if not is_last:
            x_vals = tl.where(consume, float("-inf"), x_vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        B, N, D2, D3 = x.shape
        S = D2 * D3
        K = self.topk_k
        x2 = x.reshape(B, N, S)
        out = torch.empty((B, N, K), device=x.device, dtype=x.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_K = triton.next_power_of_2(K)

        _topk_gather_hardswish_kernel[(B, N)](
            x2, out, N, S, K,
            BLOCK_S=BLOCK_S, BLOCK_K=BLOCK_K,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    num_channels = 64
    topk_k = 3
    x = torch.randn(16, num_channels, 10, 10)
    ref = nn.Hardswish()(torch.gather(x, 1, torch.topk(x, k=topk_k, dim=1).indices))
    m = ModelNew(num_channels, topk_k)
    got = m(x)
    print("ref shape", ref.shape, "got shape", got.shape)
    print("max abs err", (ref - got).abs().max().item())
    print(torch.allclose(ref, got, atol=1e-5))

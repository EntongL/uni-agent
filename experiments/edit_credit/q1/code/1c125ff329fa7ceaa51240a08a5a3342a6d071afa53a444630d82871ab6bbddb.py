import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr,
    out_ptr,
    R,          # number of rows (flattened batch)
    C,          # number of columns per row (flattened channel*height*width)
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one flattened row of the 2D tensor x [R, C].
    # It selects the top-K values in that row (torch.topk semantics:
    # descending, ties resolved by lowest index) and writes
    # hardswish(value) to out[r, k].  gather(x, 1, indices) == the top-K
    # values, so only the values are needed, not the indices.
    pid = tl.program_id(0)

    c_off = tl.arange(0, BLOCK_C)
    x_vals = tl.load(x_ptr + pid * C + c_off)

    # Iteratively peel off the current maximum, consuming the smallest index
    # first on ties to match torch.topk determinism.
    for k in tl.static_range(BLOCK_K):
        m = tl.max(x_vals)
        eq = x_vals == m
        first_idx = tl.min(tl.where(eq, c_off, BLOCK_C))
        consume = eq & (c_off == first_idx)
        # hardswish(y) = clamp(y * (y + 3) / 6, 0, 1)
        y = m * (m + 3.0) / 6.0
        y = tl.maximum(y, 0.0)
        y = tl.minimum(y, 1.0)
        tl.store(out_ptr + pid * BLOCK_K + k, y)
        x_vals = tl.where(consume, float("-inf"), x_vals)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        B, N, D2, D3 = x.shape
        K = self.topk_k
        R = B * N
        C = D2 * D3
        x2 = x.reshape(R, C)
        out = torch.empty((R, K), device=x.device, dtype=x.dtype)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_K = triton.next_power_of_2(K)

        _topk_gather_hardswish_kernel[(R,)](
            x2, out, R, C,
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K,
        )
        return out.reshape(B, N, K, D3)


if __name__ == "__main__":
    torch.manual_seed(0)
    num_channels = 64
    topk_k = 3
    x = torch.randn(16, num_channels, 10, 10)
    # flattened 2D interpretation (matches KernelGYM reference shape)
    x2 = x.reshape(16 * num_channels, 10 * 10)
    ref = nn.Hardswish()(torch.gather(x2, 1, torch.topk(x2, k=topk_k, dim=1).indices))
    m = ModelNew(num_channels, topk_k)
    got = m(x)
    print("ref shape", ref.shape, "got shape", got.shape)
    print("max abs err", (ref - got).abs().max().item())
    print(torch.allclose(ref, got, atol=1e-5))

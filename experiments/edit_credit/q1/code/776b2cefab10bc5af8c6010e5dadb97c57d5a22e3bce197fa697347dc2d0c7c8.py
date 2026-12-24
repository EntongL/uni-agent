import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(X, OUT,
                        B, H, W, K,
                        BLOCK_W: tl.constexpr):
    # One program per output column j. OUT[b, j] = sum over i of the (j+1)-th
    # largest element of row X[b, i, :], ignoring NaN (matches the reference:
    # nansum(topk(x, k).values, dim=1)).
    j = tl.program_id(0)

    offs = tl.arange(0, BLOCK_W)
    for b in tl.range(B):
        row_base = X + (b * H) * W
        acc = 0.0
        for i in tl.range(H):
            row = tl.load(row_base + i * W + offs, mask=offs < W, other=float("-inf"))
            row = tl.where(tl.isnan(row), float("-inf"), row)

            work = row
            m = float("-inf")
            for _ in tl.static_range(K):
                m = tl.max(work, axis=0)
                idx = tl.argmax(work, axis=0)
                work = tl.where(offs == idx, float("-inf"), work)

            acc += m
        OUT[b * K + j] = acc


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        K = self.k
        out = torch.zeros((B, K), dtype=x.dtype, device=x.device)

        BLOCK_W = triton.next_power_of_2(W)
        _topk_nansum_kernel[(K,)](x, out, B, H, W, K, BLOCK_W=BLOCK_W)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(
    x_ptr, out_ptr,
    N, C, S, K,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    base = x_ptr + n * C * S
    # gather the full channel row (C x S) into registers
    c = tl.arange(0, BLOCK_C)
    s = tl.arange(0, BLOCK_S)
    mask = (c[:, None] < C) & (s[None, :] < S)
    vals = tl.load(base + c[:, None] * S + s[None, :], mask=mask, other=float('-inf'))

    # keep only top-K values per channel: zero out elements that are not in top-K
    # rank of each element = number of elements in same row strictly greater
    greater = tl.sum((vals[None, :, :] > vals[:, None, :]).to(tl.int32), axis=2)
    # elements with rank < K are in the top-K (ties broken arbitrarily but consistently)
    topk_mask = greater < K
    masked = tl.where(topk_mask, vals, float('-inf'))
    max_val = tl.max(masked, axis=1)  # [BLOCK_C]

    # hardswish: x * relu6(x + 3) / 6
    hs = max_val * tl.maximum(tl.minimum(max_val + 3, 6), 0) / 6
    tl.store(out_ptr + n * C + c, hs, mask=c < C)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        N, C, S = x.shape
        out = torch.empty_like(x)
        BLOCK_C = 128
        BLOCK_S = 128
        grid = (N,)
        _topk_hardswish_kernel[grid](
            x, out, N, C, S, self.topk_k,
            BLOCK_C=BLOCK_C, BLOCK_S=BLOCK_S,
        )
        return out

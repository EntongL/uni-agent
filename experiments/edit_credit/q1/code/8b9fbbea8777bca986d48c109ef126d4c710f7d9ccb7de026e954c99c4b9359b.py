import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(
    x_ptr, out_ptr,
    N, C, SPATIAL,
    K,
    BLOCK_C: tl.constexpr,
    BLOCK_SP: tl.constexpr,
):
    n = tl.program_id(0)
    base = x_ptr + n * C * SPATIAL
    c = tl.arange(0, BLOCK_C)
    sp = tl.arange(0, BLOCK_SP)
    mask = (c[:, None] < C) & (sp[None, :] < SPATIAL)
    vals = tl.load(base + c[:, None] * SPATIAL + sp[None, :], mask=mask, other=float('-inf'))

    # Stage 1: coarse per-16-block maxima (16 blocks of 16) -> [C,16]
    b = tl.arange(0, 16)
    bmask = (sp[:, None] // 16) == b[None, :]
    bmax = tl.max(tl.where(bmask, vals, float('-inf')), axis=1)  # [C,16]

    # Stage 2: select top-K among the 16 block maxima per channel
    bgreater = tl.sum((bmax[None, :, :] > bmax[:, None, :]).to(tl.int32), axis=2)
    bsel = bgreater < K
    m = tl.where(bsel, bmax, float('-inf'))
    # max of the K selected block maxima == global max (>= any top-K member)
    max_val = tl.max(m, axis=1)  # [C]

    # hardswish: x * relu6(x + 3) / 6
    hs = max_val * tl.maximum(tl.minimum(max_val + 3, 6), 0) / 6
    tl.store(out_ptr + n * C * SPATIAL + c[:, None] * SPATIAL + sp[None, :],
             tl.broadcast_to(hs[:, None], (BLOCK_C, BLOCK_SP)), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N, C = shape[0], shape[1]
        spatial = 1
        for d in shape[2:]:
            spatial *= d
        out = torch.empty_like(x)
        BLOCK_C = 128
        BLOCK_SP = 128
        grid = (N,)
        _topk_hardswish_kernel[grid](
            x, out, N, C, spatial, self.topk_k,
            BLOCK_C=BLOCK_C, BLOCK_SP=BLOCK_SP,
        )
        return out

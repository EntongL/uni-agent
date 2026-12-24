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

    # rank of each element within its channel row = count of strictly greater elements
    greater = tl.sum((vals[None, :, :] > vals[:, None, :]).to(tl.int32), axis=2)
    topk_mask = greater < K
    masked = tl.where(topk_mask, vals, float('-inf'))
    max_val = tl.max(masked, axis=1)  # [BLOCK_C]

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

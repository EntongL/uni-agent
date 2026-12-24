import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(
    x_ptr, out_ptr,
    C, SPATIAL,
    K,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    base = x_ptr + n * C * SPATIAL
    row_off = tl.arange(0, BLOCK)
    c = row_off // SPATIAL
    sp = row_off % SPATIAL
    valid = row_off < (C * SPATIAL)
    vals = tl.load(base + row_off, mask=valid, other=float('-inf'))

    # Per-element rank within its channel: count of elements in the same
    # channel strictly greater.  Elements with rank < K are exactly the
    # top-K members (ties broken consistently), so tl.max over them equals
    # the maximum of torch.topk(x, k=K, dim=1).
    same_channel = (row_off // SPATIAL) == (row_off[:, None] // SPATIAL)
    greater = tl.sum(
        ((vals[None, :] > vals[:, None]) & same_channel).to(tl.int32), axis=1)
    topk_mask = (greater < K) & valid
    masked = tl.where(topk_mask, vals, float('-inf'))
    max_val = tl.max(masked, axis=0)  # scalar: maximum over the top-K members

    # hardswish: x * relu6(x + 3) / 6
    hs = max_val * tl.maximum(tl.minimum(max_val + 3, 6), 0) / 6

    # gather the per-channel max into every spatial slot of that channel
    gather_mask = valid
    tl.store(out_ptr + n * C * SPATIAL + row_off,
             tl.broadcast_to(hs, (BLOCK,)), mask=gather_mask)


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
        grid = (N,)
        _topk_hardswish_kernel[grid](
            x, out, C, spatial, self.topk_k,
            BLOCK=C * spatial,
        )
        return out

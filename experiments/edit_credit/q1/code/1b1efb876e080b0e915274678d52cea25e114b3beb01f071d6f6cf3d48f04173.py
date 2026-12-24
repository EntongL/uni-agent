import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_hardswish_kernel(x_ptr, out_ptr, C, spatial,
                           topk_k: tl.constexpr, BLOCK_C: tl.constexpr):
    # each program handles one (n, h, w) position -> spatial such positions
    pos = tl.program_id(0)
    # x layout: [N, C, spatial]; element (n, c, p) at n*C*spatial + c*spatial + p
    n = pos // spatial
    p = pos % spatial
    base = x_ptr + n * C * spatial + p
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    vals = tl.load(base + cols * spatial, mask=mask, other=float('-inf'))
    result = tl.zeros([topk_k], dtype=vals.dtype)
    remaining = vals
    for k in tl.range(0, topk_k):
        m = tl.max(remaining)
        result = tl.where(tl.arange(0, topk_k) == k, m, result)
        remaining = tl.where(remaining == m, float('-inf'), remaining)
    hs = result * tl.maximum(tl.minimum(result + 3, 6), 0) / 6
    # out layout: [N, topk_k, spatial]
    out_base = out_ptr + n * topk_k * spatial + p
    tl.store(out_base + tl.arange(0, topk_k) * spatial, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        spatial = H * W
        rows = N * spatial
        out = torch.empty((N, self.topk_k, H, W), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        _topk_hardswish_kernel[(rows,)](x, out, C, spatial,
                                        topk_k=self.topk_k,
                                        BLOCK_C=BLOCK_C)
        return out

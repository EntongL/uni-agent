import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr, topk_k, N, H, W,
                                  HW_BLOCK: tl.constexpr):
    # x shape: (B, N, H, W). Output shape: (B, topk_k, H, W).
    # out[b, j, p] = hardswish(x[b, indices[b, j, p], p])
    # indices from torch.topk(x, k, dim=1): for each (b, p), topk over N channels.
    b = tl.program_id(0)
    j = tl.program_id(1)
    hw_tile = tl.program_id(2)
    hw = H * W
    p_start = hw_tile * HW_BLOCK
    p_offs = p_start + tl.arange(0, HW_BLOCK)
    p_mask = p_offs < hw
    n_offs = tl.arange(0, 64)
    n_mask = n_offs < N
    # vals[n, p] = x[b, n, p]
    vals = tl.load(x_ptr + b * N * hw + n_offs[:, None] * hw + p_offs[None, :],
                   mask=n_mask[:, None] & p_mask[None, :], other=float('-inf'))
    # find j-th largest along axis 0 (N) for each column p
    cur = vals
    for _ in range(j):
        idx = tl.argmax(cur, axis=0)
        cur = tl.where(n_offs[:, None] == idx[None, :], float('-inf'), cur)
    m = tl.max(cur, axis=0)  # [HW_BLOCK]
    hs = m * tl.minimum(tl.maximum(m + 3, 0), 6) / 6
    tl.store(out_ptr + (b * topk_k + j) * hw + p_offs, hs, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        hw = H * W
        HW_BLOCK = 32
        num_hw_tiles = (hw + HW_BLOCK - 1) // HW_BLOCK
        out = torch.empty((B, self.topk_k, H, W), dtype=x.dtype, device=x.device)
        grid = (B, self.topk_k, num_hw_tiles)
        _topk_gather_hardswish_kernel[grid](
            x, out, self.topk_k, N, H, W,
            HW_BLOCK=HW_BLOCK,
            num_warps=2,
        )
        return out

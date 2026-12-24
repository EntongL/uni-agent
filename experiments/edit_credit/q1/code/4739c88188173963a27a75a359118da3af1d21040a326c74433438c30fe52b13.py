import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(
    x_ptr, out_ptr,
    num_channels, topk_k,
    N,  # channels * H * W
    BLOCK_N: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    base = x_ptr + batch_idx * N

    # Load the full channel row for this batch element
    # N = num_channels * H * W
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))

    # We need topk_k largest values from the whole row.
    # Iteratively find max, record it, then zero it out.
    result = tl.zeros((topk_k,), dtype=tl.float32)
    for k in tl.range(0, topk_k):
        m = tl.max(vals)
        # find index of max (first occurrence)
        max_idx = tl.argmax(vals, axis=0)
        result = tl.where(tl.arange(0, topk_k) == k, m, result)
        # zero out the max element so next iteration finds the next largest
        vals = tl.where(offs == max_idx, float('-inf'), vals)

    # Hardswish: x * relu6(x + 3) / 6
    hs = result * tl.minimum(tl.maximum(result + 3, 0), 6) / 6

    out_offs = tl.arange(0, topk_k)
    tl.store(out_ptr + batch_idx * topk_k + out_offs, hs)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k
        self.num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (B, C, H, W); topk over dim=1 (channels)
        # For each batch element, we treat the C*H*W as one flat row
        B = shape[0]
        N = shape[1] * shape[2] * shape[3]
        out = torch.empty((B, self.topk_k), dtype=x.dtype, device=x.device)

        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2

        grid = (B,)
        _topk_gather_hardswish_kernel[grid](
            x, out,
            self.num_channels, self.topk_k,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out

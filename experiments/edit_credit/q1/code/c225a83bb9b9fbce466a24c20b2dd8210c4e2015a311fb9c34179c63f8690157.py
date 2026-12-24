import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr, topk_k, N, H, W):
    # x shape: (B, N, H, W). Output shape: (B, topk_k, H, W).
    # out[b, j, h, w] = hardswish(x[b, indices[b, j], h, w])
    # where indices[b, j] are the topk_k argmax positions along dim=N.
    b = tl.program_id(0)
    j = tl.program_id(1)
    # Find the j-th largest index along dim N for this batch.
    # Load the per-channel max reduction is not needed; we need argmax over N
    # of x[b, :, h, w]... but indices come from topk over dim=1 of the whole x.
    # torch.topk(x, k, dim=1) operates elementwise over the (H*W) trailing dims:
    # for each (b, h, w), it picks topk over the N channel values.
    # So indices[b, j, h, w] depends on (h, w). Output is (B, k, H, W).
    hw = H * W
    offs = tl.arange(0, 128)
    hw_mask = offs < hw
    # For each trailing position p in [0, hw), we have N channel values x[b, n, p].
    # We need the j-th largest channel index, then gather x[b, that_index, p].
    # Process all hw positions in one program.
    n_offs = tl.arange(0, 128)
    n_mask = n_offs < N
    # vals[n, p] = x[b, n, p]
    # load as 2D: [N, HW]
    vals = tl.load(x_ptr + b * N * H * W + n_offs[:, None] * H * W + offs[None, :],
                   mask=n_mask[:, None] & hw_mask[None, :], other=float('-inf'))
    # For each column p, find the j-th largest value along axis 0 (N).
    # Iteratively remove max j times.
    cur = vals
    for _ in range(j):
        m = tl.max(cur, axis=0)
        idx = tl.argmax(cur, axis=0)
        cur = tl.where(n_offs[:, None] == idx[None, :], float('-inf'), cur)
    # j-th largest value per column
    m = tl.max(cur, axis=0)  # [HW]
    # hardswish
    hs = m * tl.minimum(tl.maximum(m + 3, 0), 6) / 6
    tl.store(out_ptr + (b * topk_k + j) * H * W + offs, hs, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        out = torch.empty((B, self.topk_k, H, W), dtype=x.dtype, device=x.device)
        grid = (B, self.topk_k)
        _topk_gather_hardswish_kernel[grid](
            x, out, self.topk_k, N, H, W,
            num_warps=4,
        )
        return out

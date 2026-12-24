import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_gather_hardswish_kernel(x_ptr, out_ptr, topk_k, N, H, W):
    # Each program handles one (batch, channel) pair.
    # x shape: (B, N, H, W), channel dim is N (dim=1)
    # Output shape matches reference: (B, N, H, W) flattened to (B*N*H*W)
    # The topk_k gathered max values (with hardswish) are placed at their
    # original indices; all other positions are hardswish(0) = 0.
    b = tl.program_id(0)
    n = tl.program_id(1)
    base = b * N * H * W + n * H * W
    hw = H * W
    offs = tl.arange(0, 128)
    mask = offs < hw
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))

    # Output initialized to 0 (hardswish(0) = 0)
    out_vals = tl.zeros([128], dtype=x_ptr.dtype.element_ty)

    for k in range(topk_k):
        m = tl.max(vals)
        idx = tl.argmax(vals, axis=0)
        # hardswish: x * relu6(x + 3) / 6
        hs = m * tl.minimum(tl.maximum(m + 3, 0), 6) / 6
        out_vals = tl.where(offs == idx, hs, out_vals)
        # remove the max element
        vals = tl.where(offs == idx, float('-inf'), vals)

    tl.store(out_ptr + base + offs, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, topk_k):
        super().__init__()
        self.topk_k = topk_k

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        out = torch.zeros((B, N, H, W), dtype=x.dtype, device=x.device)
        grid = (B, N)
        _topk_gather_hardswish_kernel[grid](
            x, out, self.topk_k, N, H, W,
            num_warps=1,
        )
        return out

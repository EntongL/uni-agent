import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, Out, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # X: [B, C, HW] (flattened H*W), C=256, HW=4096
    # Out: [B, C, 1, 1]
    # out[b,c] = pooled[b,c] * sum_j pooled[b,j]
    # pooled[b,c] = sum(X[b,c,:]) / HW
    # grid: (B,)
    b = tl.program_id(0)
    # First pass: compute sum of all X values for this batch (total_sum)
    total_sum = 0.
    for c0 in range(0, 256, BLOCK_C):
        for hw0 in range(0, HW, BLOCK_HW):
            ptr = X + b * 256 * HW + (c0 + tl.arange(0, BLOCK_C))[:, None] * HW + (hw0 + tl.arange(0, BLOCK_HW))[None, :]
            vals = tl.load(ptr, mask=((hw0 + tl.arange(0, BLOCK_HW))[None, :] < HW), other=0.)
            total_sum += tl.sum(vals, 0)
    # total_sum = sum of all X[b,:,:], so sum_j pooled[b,j] = total_sum / HW
    # Second pass: write output
    for c0 in range(0, 256, BLOCK_C):
        col_sum = tl.zeros((BLOCK_C,), dtype=X.dtype)
        for hw0 in range(0, HW, BLOCK_HW):
            ptr = X + b * 256 * HW + (c0 + tl.arange(0, BLOCK_C))[:, None] * HW + (hw0 + tl.arange(0, BLOCK_HW))[None, :]
            vals = tl.load(ptr, mask=((hw0 + tl.arange(0, BLOCK_HW))[None, :] < HW), other=0.)
            col_sum += tl.sum(vals, 1)
        pooled_c = col_sum / HW
        out_val = pooled_c * (total_sum / HW)
        tl.store(Out + b * 256 + c0 + tl.arange(0, BLOCK_C), out_val)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = x.new_empty(B, C, 1, 1)
        BLOCK_C = 32
        BLOCK_HW = 128
        _fused_kernel[(B,)](x, out, HW, BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out

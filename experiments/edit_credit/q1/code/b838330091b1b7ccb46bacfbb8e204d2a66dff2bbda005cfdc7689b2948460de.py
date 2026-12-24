import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total elements = H * W per batch slice; we process one batch element per program chunk
    # Input shape: (B, H, W). Softmax along dim=1 (H axis).
    # Each program handles a set of (batch, width) columns, loading H values.
    total_cols = H * W  # not quite; let's think differently.
    # Actually: for each (batch, w) pair, we load H values along dim 1, softmax, cos, store.
    # Total (batch, w) pairs = B * W. We don't know B here, so pass total pairs.
    # Let's restructure: pass B and W, loop over b*w pairs.
    B = tl.num_programs(0)  # placeholder, we'll use a different approach
    # Simpler: pass total number of columns (B*W) and loop.
    # For each column index c in [0, B*W):
    #   b = c // W, w = c % W
    #   load X[b, :, w] -> H values
    #   softmax along H
    #   cos
    #   store to Out[b, :, w]
    pass


@triton.jit
def _softmax_cos_kernel_v2(X, Out, B, H, W, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_cols = B * W
    for c in range(pid, total_cols, num_progs):
        b = c // W
        w = c % W
        rows = tl.arange(0, BLOCK_H)
        mask = rows < H
        # X is (B, H, W), so X[b, h, w] is at offset b*H*W + h*W + w
        x = tl.load(X + b * H * W + rows * W + w, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        e = e / tl.sum(e, axis=0)
        y = tl.cos(e)
        tl.store(Out + b * H * W + rows * W + w, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        grid = (256,)
        _softmax_cos_kernel_v2[grid](x, out, B, H, W, BLOCK_H=32)
        return out

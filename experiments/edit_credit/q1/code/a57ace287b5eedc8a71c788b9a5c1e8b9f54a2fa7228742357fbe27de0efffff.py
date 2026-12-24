import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * BLOCK
    cols = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + base + cols)
    # vals[i] = (val[i] < threshold) ? 1 : 0   ->  int32 vector
    eq = tl.where(vals < threshold, 1, 0)
    # scalar int32: count of elements >= threshold (0 .. BLOCK)
    viol = tl.sum(eq)
    # all_lt iff no violation: BLOCK - viol  (BLOCK int => int32 scalar)
    tl.store(out_ptr + row, BLOCK - viol)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), device=x.device, dtype=torch.int32)
        BLOCK = self.num_features
        grid = (batch_size,)
        _all_lt_kernel[grid](x, out, self.threshold, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_features
    # Load all features for this row in tiles
    result = tl.full((1,), 1, dtype=tl.int32)
    for offset in range(0, num_features, BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < num_features
        vals = tl.load(x_ptr + base + cols, mask=mask, other=threshold + 1)
        # all values must be < threshold
        result = result & tl.min(tl.where(vals < threshold, 1, 0).to(tl.int32))
    tl.store(out_ptr + row, result.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out = torch.empty((batch_size, 1), device=x.device, dtype=torch.float32)
        BLOCK = 32
        grid = (batch_size,)
        _all_lt_kernel[grid](x, out, self.num_features, self.threshold, BLOCK=BLOCK)
        return out

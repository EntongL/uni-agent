import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, num_features, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_features
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    vals = tl.load(x_ptr + base + cols, mask=mask, other=threshold + 1)
    # count of elements >= threshold must be 0
    violations = tl.sum(tl.where(vals >= threshold, 1.0, 0.0))
    result = tl.where(violations == 0, 1.0, 0.0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        out_flat = torch.empty((batch_size,), device=x.device, dtype=torch.float32)
        BLOCK = 32
        grid = (batch_size,)
        _all_lt_kernel[grid](x, out_flat, self.num_features, self.threshold, BLOCK=BLOCK)
        return out_flat.reshape(batch_size, 1)

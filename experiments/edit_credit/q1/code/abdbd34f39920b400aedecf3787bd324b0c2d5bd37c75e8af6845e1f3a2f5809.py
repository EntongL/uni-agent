import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, threshold, num_features,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_features
    # Load all features for this row in tiles
    result = 1  # all true so far
    for offset in range(0, num_features, BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        mask = cols < num_features
        vals = tl.load(x_ptr + base + cols, mask=mask, other=threshold + 1)
        # if any val >= threshold, result is false
        if tl.min(tl.where(vals < threshold, 1, 0)) == 0:
            result = 0
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=torch.int32, device=x.device)
        batch = x.shape[0]
        BLOCK = 32
        grid = (batch,)
        _all_lt_kernel[grid](x, out, self.threshold, self.num_features,
                             BLOCK=BLOCK)
        return out.bool()

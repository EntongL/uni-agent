import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, threshold, num_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_features
    vals = tl.load(base + offsets, mask=mask, other=float('inf'))
    lt = vals < threshold
    # out is True iff all valid entries are < threshold.
    # Masked entries contribute True (all() ignores them).
    result = tl.min(tl.where(mask, lt, 1), 0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        nf = self.num_features
        out = torch.empty((batch, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(nf)
        _all_lt_kernel[(batch,)](x, out, self.threshold, nf, BLOCK_SIZE=BLOCK_SIZE)
        return out

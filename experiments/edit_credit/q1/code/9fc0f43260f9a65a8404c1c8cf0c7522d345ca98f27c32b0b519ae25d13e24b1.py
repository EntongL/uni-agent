import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(x_ptr, out_ptr, threshold,
                   num_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    acc = 1
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, num_features, BLOCK_SIZE):
        idx = start + offs
        mask = idx < num_features
        vals = tl.load(base + idx, mask=mask)
        ok = (vals < threshold) & mask
        acc = acc & tl.min(ok.to(tl.int32))
    tl.store(out_ptr + row, acc.to(tl.int1))


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        batch = x.shape[0]
        num_features = self.num_features
        out = torch.empty((batch, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_features)
        _all_lt_kernel[(batch,)](x, out, self.threshold, num_features,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, OUT, threshold,
                   batch_size, num_features,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * num_features
    all_lt = 1
    for start in tl.range(0, num_features, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < num_features
        x = tl.load(base + offs, mask=mask)
        ok = tl.where(mask, (x < threshold), True)
        all_lt = all_lt & tl.min(ok.to(tl.int1), 0)
    tl.store(OUT + row, all_lt.to(tl.int1))


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        batch_size = x.shape[0]
        num_features = self.num_features
        out = torch.empty((batch_size, 1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_features)
        _all_lt_kernel[(batch_size,)](
            x, out, self.threshold,
            batch_size, num_features,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

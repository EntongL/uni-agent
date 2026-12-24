import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def all_lt_kernel(X, Out, threshold, NUM_FEAT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM_FEAT
    vals = tl.load(X + row * NUM_FEAT + offs, other=1e9, mask=mask)
    all_lt = tl.min((vals < threshold).to(vals.dtype))
    tl.store(Out + row, all_lt)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty(batch, 1, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(self.num_features)
        all_lt_kernel[(batch,)](x, out, self.threshold, self.num_features, BLOCK)
        return out.view(batch, 1)

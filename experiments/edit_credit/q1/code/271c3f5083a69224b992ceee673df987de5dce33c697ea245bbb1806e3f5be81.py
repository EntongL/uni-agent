import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_mean_kernel(X, OUT,
                       d,
                       BLOCK_SIZE: tl.constexpr):
    # X: (batch, d) contiguous
    # OUT: (batch, d) contiguous
    # out[b, j] = (1/d) * sum_{k=0}^{d-1} X[b, k]
    b = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_SIZE)
    mask_j = offs_j < d
    row = X + b * d
    vals = tl.load(row + offs_j, mask=mask_j, other=0.0)
    rowmean = tl.sum(vals, axis=0) / d
    tl.store(OUT + b * d + offs_j, rowmean, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        d = self.attention_head_size
        B = x.shape[0]
        x2 = torch.unsqueeze(x, dim=1).contiguous()
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(d)
        _attn_mean_kernel[(B,)](x2, out, d, BLOCK_SIZE=BLOCK_SIZE)
        return torch.squeeze(out, dim=1)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_mean_kernel(X, OUT,
                       d,
                       BLOCK_SIZE: tl.constexpr):
    # X: (B, d) contiguous
    # OUT: (B, d) contiguous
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
        x2 = x.reshape(B, d).contiguous()
        out = torch.empty(B, d, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(d)
        _probe_mean_kernel[(B,)](x2, out, d, BLOCK_SIZE=BLOCK_SIZE)
        return out

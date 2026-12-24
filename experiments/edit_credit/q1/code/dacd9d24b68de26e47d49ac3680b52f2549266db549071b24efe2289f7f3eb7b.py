import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, Out, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < S
    # Load with mask, pad with very negative value so cumsum is unaffected for valid positions
    # Actually for cumsum, padding with 0 at the end is fine since we only care about positions < S
    x = tl.load(X + row * S + cols, mask=mask, other=0.0)
    # Compute inclusive cumsum along the block dimension
    cs = tl.cumsum(x, 0)
    # Softmax: subtract max for numerical stability
    m = tl.max(cs, 0)
    e = tl.exp(cs - m)
    # Zero out padded positions before summing
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    result = e / s
    tl.store(Out + row * S + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _cumsum_softmax_kernel[(B,)](x, out, S, BLOCK_SIZE=BLOCK_SIZE)
        return out

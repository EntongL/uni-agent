import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr,
                        N,
                        BLOCK_SIZE: tl.constexpr):
    """One program per row: out[r, c] = sum_{k <= c} relu(x[r, k])."""
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    # exclusive inclusive-prefix sum
    prefix = tl.cumsum(vals, axis=0)
    out_base = out_ptr + row * N
    tl.store(out_base + offs, prefix, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_cumsum_kernel[(x.numel() // N,)](
            x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr,
                              M, C,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * C
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    x = tl.load(base + offs, mask=mask)
    # clamp to [0, 1]
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, 1.0)

    row_max = tl.max(x, 0)
    shifted = x - row_max
    exp_shifted = tl.exp(shifted)
    denom = tl.sum(exp_shifted, 0)

    out = shifted + (row_max - tl.log(denom))

    tl.store(out_ptr + row * C + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.size(0)
        C = x.numel() // M
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(C)
        _clamp_log_softmax_kernel[(M,)](x, out, M, C, BLOCK_SIZE=BLOCK_SIZE)
        return out

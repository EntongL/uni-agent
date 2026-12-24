import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x = tl.clamp(x, 0.0, 1.0)
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    out = x - xmax - tl.log(denom)
    out_ptr = out_ptr + row * N
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.view(x.size(0), -1)
        M, N = x2.shape
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)

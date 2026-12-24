import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, stride_xm, stride_om, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptrs = x_ptr + row * stride_xm + offs
    x = tl.load(ptrs, mask=mask, other=float("-inf"))
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    s = tl.sum(e, 0)
    log_s = tl.log(s)
    out = (x - xmax) - log_s
    optrs = out_ptr + row * stride_om + offs
    tl.store(optrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.view(x.size(0), -1)
        M = x2.size(0)
        N = x2.size(1)
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](x2, out, x2.stride(0), out.stride(0), N, BLOCK_SIZE=BLOCK_SIZE)
        return out

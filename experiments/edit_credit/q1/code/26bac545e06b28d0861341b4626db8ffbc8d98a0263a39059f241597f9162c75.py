import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, OUT,
                              N,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = row * N
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))
    x = tl.clamp(x, 0.0, 1.0)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    out = tl.log(e / s)
    tl.store(OUT + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.view(x.size(0), -1)
        M, N = x2d.shape
        x2d = x2d.contiguous()
        out = torch.empty_like(x2d)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(M,)](x2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask)
    x = tl.clamp(x, 0.0, 1.0)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    out = tl.log(e) - tl.log(s)
    tl.store(out_ptr + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.view(x.size(0), -1)
        B, N = x2.shape
        out = torch.empty_like(x2)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _clamp_log_softmax_kernel[(B,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)

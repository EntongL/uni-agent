import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         M, N, C, S,
                         BLOCK_SIZE: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)

    base = (pid_c * S + pid_s) * M
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    sig = tl.sigmoid(2.0 * x)
    t = 2.0 * sig - 1.0
    tmax = tl.max(t, axis=0)
    e = tl.exp(t - tmax)
    ssum = tl.sum(e, axis=0)
    out = e / ssum
    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        M = B * H * W
        N = C * W
        x = x.contiguous()
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(M)
        _tanh_softmax_kernel[(C, W)](x, out, M, N, C, W, BLOCK_SIZE=BLOCK_SIZE)
        return out

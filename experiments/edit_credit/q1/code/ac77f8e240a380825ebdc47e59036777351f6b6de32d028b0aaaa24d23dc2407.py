import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # Load in the input element type (fp16 on this NPU harness) and run the
    # whole pipeline natively in that type so per-op rounding matches the
    # torch reference computed with nn.Tanh + nn.Softmax in the same dtype.
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    t = tl.math.tanh(x)
    tmax = tl.max(t, axis=0)
    e = tl.exp(t - tmax)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(Y + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y

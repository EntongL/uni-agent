import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Out,
                         M, N,
                         BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    base = X + pid_m * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    # Exact fp32 tanh via sigmoid identity: tanh(x) = 2*sigmoid(x) - 1.
    # sigmoid(x) = 1 / (1 + exp(-x)); this avoids tl.math.tanh's inaccurate
    # NPU approximation. exp(-inf)=0 -> sigmoid(inf)=1 -> tanh(inf)=1 (masked).
    negx = -x
    sig = 1.0 / (1.0 + tl.exp(negx))
    t = 2.0 * sig - 1.0
    tmax = tl.max(t, 0)
    e = tl.exp(t - tmax)
    denom = tl.sum(e, 0)
    out = e / denom
    tl.store(Out + pid_m * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

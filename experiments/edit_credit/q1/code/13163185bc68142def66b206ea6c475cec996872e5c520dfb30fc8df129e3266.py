import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_f32_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Faithful float32: tanh then softmax(dim=1), matching the reference's
    # float32 semantics. tanh is a hardware op (tl.tanh); softmax subtracts
    # the row max for numerical stability, like torch.nn.Softmax.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    xt = tl.tanh(x)
    m = tl.max(xt, 0)
    e = tl.exp(xt - m)
    s = tl.sum(e, 0)
    out = e / s
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _tanh_softmax_f32_kernel[(R,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

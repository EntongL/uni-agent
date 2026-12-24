import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    # tanh: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * x)
    tanh_x = (e2 - 1.0) / (e2 + 1.0)
    mx = tl.max(tanh_x, 0)
    shifted = tanh_x - mx
    e = tl.exp(shifted)
    denom = tl.sum(e, 0)
    out = e / denom
    tl.store(OUT + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        n = x.shape[-2]
        flat = x.view(-1, n)
        rows = flat.shape[0]
        out = torch.empty_like(flat)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _tanh_softmax_kernel[(rows,)](flat, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)

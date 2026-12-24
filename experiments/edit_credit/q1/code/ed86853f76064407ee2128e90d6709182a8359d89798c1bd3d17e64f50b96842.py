import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_clamp_min_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    isneg = (x == float('-inf')).to(x.dtype)
    result = tl.maximum(isneg, 0.0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _isneginf_clamp_min_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out

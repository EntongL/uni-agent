import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + offs)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    tl.store(Y + row * N + offs, e / tl.sum(e, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n = self.input_features
        block = triton.next_power_of_2(n)
        y = torch.empty_like(x)
        _softmax_kernel[(x.shape[0],)](x, y, n, BLOCK=block)
        r = torch.rand(x.shape[0], n, device=x.device)
        return torch.logical_or(y, r)

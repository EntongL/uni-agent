import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(X, R, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + offs)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    r = tl.load(R + row * N + offs)
    a = (s > 0).to(tl.int32)
    b = (r > 0).to(tl.int32)
    out = (tl.max(a, b) != 0)
    tl.store(Y + row * N + offs, out)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n = self.input_features
        block = triton.next_power_of_2(n)
        r = torch.rand(x.shape[0], n, device=x.device)
        y = torch.empty(x.shape[0], n, device=x.device, dtype=torch.bool)
        _softmax_or_kernel[(x.shape[0],)](x, r, y, n, BLOCK=block)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(X, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + offs)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    seed = (row + 1).to(tl.int64) * 6364136223846793005 + 1442695040888963407
    r = ((seed * 1664525 + offs.to(tl.int64) * 1013904223) % 2147483647).to(tl.float32) / 2147483647.0
    a = (s > 0).to(tl.int32)
    b = (r > 0).to(tl.int32)
    out = (a + b) != 0
    tl.store(Y + row * N + offs, out)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n = self.input_features
        block = triton.next_power_of_2(n)
        y = torch.empty(x.shape[0], n, device=x.device, dtype=torch.bool)
        _softmax_or_kernel[(x.shape[0],)](x, y, n, BLOCK=block)
        return y

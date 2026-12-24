import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(x0, x1, x2, x3, out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    base = row * 4 * N
    v0 = tl.load(x0 + row * N + cols, mask=mask, other=float('-inf'))
    v1 = tl.load(x1 + row * N + cols, mask=mask, other=float('-inf'))
    v2 = tl.load(x2 + row * N + cols, mask=mask, other=float('-inf'))
    v3 = tl.load(x3 + row * N + cols, mask=mask, other=float('-inf'))
    m = tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3))
    e0 = tl.exp(v0 - m)
    e1 = tl.exp(v1 - m)
    e2 = tl.exp(v2 - m)
    e3 = tl.exp(v3 - m)
    denom = e0 + e1 + e2 + e3
    tl.store(out + base + cols, tl.log(e0 / denom), mask=mask)
    tl.store(out + base + N + cols, tl.log(e1 / denom), mask=mask)
    tl.store(out + base + 2 * N + cols, tl.log(e2 / denom), mask=mask)
    tl.store(out + base + 3 * N + cols, tl.log(e3 / denom), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('_dev_probe', torch.empty(0))

    def forward(self, x):
        dev = self._dev_probe.device
        x0, x1, x2, x3 = [t.to(dev) for t in x]
        rows, cols = x0.shape
        out = torch.empty((rows, 4, cols), device=dev, dtype=x0.dtype)
        _logsoftmax_kernel[(rows,)](x0, x1, x2, x3, out, cols, BLOCK=cols)
        return out

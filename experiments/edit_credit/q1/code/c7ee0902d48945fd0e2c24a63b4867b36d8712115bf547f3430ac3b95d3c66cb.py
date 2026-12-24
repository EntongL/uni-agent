import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(X, ISIN, OUT, x_numel, ISIN_M, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    xoff = pid * tl.arange(0, 1)
    xmask = xoff < x_numel
    ax = tl.abs(tl.load(X + xoff, mask=xmask, other=0.0))
    found = tl.zeros([1], dtype=tl.int32)
    for c in range(0, ISIN_M, CHUNK):
        ioff = c + tl.arange(0, CHUNK)
        imask = ioff < ISIN_M
        iv = tl.load(ISIN + ioff, mask=imask, other=0.0)
        m = tl.sum((ax == iv).to(tl.int32))
        found = found + m
    out = (found > 0).to(tl.int8)
    tl.store(OUT + xoff, out, mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x_numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        ISIN_M = self.isin_input.numel()
        CHUNK = triton.next_power_of_2(ISIN_M)
        grid = (x_numel,)
        _abs_isin_kernel[grid](x, self.isin_input, out, x_numel, ISIN_M, CHUNK)
        return out

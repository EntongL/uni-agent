import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, N, C, W, BLOCK: tl.constexpr):
    # grid over (n, c)
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (n * C + c) * W
    out_base = Out + (n * C + c) * W

    x = tl.load(base + tl.arange(0, W)).to(tl.float32)
    m = tl.max(x, 0)
    x = x - m
    e = tl.exp(x)
    s = tl.sum(e, 0)
    lse = m + tl.log(s)
    out = x - tl.log(s)
    tl.store(out_base + tl.arange(0, W), tl.abs(out).to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n, c, h, w = x.shape
        W = h * w
        # flatten to (n, c, W) view
        xv = x.view(n, c, W)
        ov = out.view(n, c, W)
        _logsoftmax_abs_kernel[(n, c)](xv, ov, W, c, W, BLOCK=256)
        return out

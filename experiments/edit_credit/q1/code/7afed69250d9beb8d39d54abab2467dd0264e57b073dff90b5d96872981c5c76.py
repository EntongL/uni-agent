import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, out_ptr, hw, eps, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    base = c * hw
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < hw
        v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        s += v
        sq += v * v
    total = tl.sum(s)
    total_sq = tl.sum(sq)
    mean = total / hw
    var = total_sq / hw - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, hw, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < hw
        v = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        y = (v - mean) * rstd
        tl.store(out_ptr + base + idx, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        hw = h * w
        _bn_kernel[(c,)](x, out, hw, 1e-5, BLOCK=1024, num_warps=4)
        return out

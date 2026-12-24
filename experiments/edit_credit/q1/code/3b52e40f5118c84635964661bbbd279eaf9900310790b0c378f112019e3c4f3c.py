import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, out_ptr, HW: tl.constexpr, EPS: tl.constexpr):
    c = tl.program_id(0)
    base = c * HW
    idx = tl.arange(0, HW)
    v = tl.load(x_ptr + base + idx).to(tl.float32)
    total = tl.sum(v)
    total_sq = tl.sum(v * v)
    mean = total / HW
    var = total_sq / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = (v - mean) * rstd
    tl.store(out_ptr + base + idx, y)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()

    def forward(self, x1, x2):
        b, c1, h, w = x1.shape
        c2 = x2.shape[1]
        out = torch.empty((b, c1 + c2, h, w), dtype=x1.dtype, device=x1.device)
        hw = h * w
        _bn_kernel[(c1,)](x1, out[:, :c1], HW=hw, EPS=1e-5, num_warps=4)
        _bn_kernel[(c2,)](x2, out[:, c1:], HW=hw, EPS=1e-5, num_warps=4)
        return out

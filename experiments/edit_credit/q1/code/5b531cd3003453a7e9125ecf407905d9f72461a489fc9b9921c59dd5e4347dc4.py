import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(X, OUT, N, C, CHW, HW, W, sf, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for i in tl.range(pid * BLOCK, N, npg * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        b = offs // CHW
        rem = offs - b * CHW
        c = rem // HW
        hw = rem - c * HW
        h = hw // W
        w = hw - h * W
        idx = b * CHW + c * HW + h * W + w
        xm = tl.load(X + idx + tl.arange(0, C) * HW, mask=mask)
        x_max = tl.max(xm, 0)
        x = tl.load(X + idx, mask=mask)
        tl.store(OUT + idx, x * sf * x_max, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape[0], x.shape[self.dims], x.shape[self.dims + 1], x.shape[self.dims + 2]
        HW = H * W
        CHW = C * HW
        N = B * CHW
        out = torch.empty_like(x)
        _max_multiply_kernel[(256,)](x, out, N, C, CHW, HW, W, float(self.scaling_factor), BLOCK=1024)
        return out

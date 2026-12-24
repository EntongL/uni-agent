import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    X, W, Y,
    NROW,              # number of rows = B * C (contiguous (C, R) rows)
    R,                 # contiguous length of the dim-1 feature row (= H * Wd)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)          # feature index c in [0, C)
    w = tl.load(W + pid)

    offs = tl.arange(0, R)          # (R,) contiguous offset inside the row

    for row in range(0, NROW):
        base = row * R + pid
        x = tl.load(X + base + offs)
        h = tl.where(x > 0, x, x * w)
        ss = tl.sum(h * h, 0)
        rstd = tl.rsqrt(ss)
        tl.store(Y + base + offs, h * rstd)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        w = self.prelu.weight.contiguous()
        out = torch.empty_like(x)

        if x.dim() == 4:
            B, C, H, Wd = x.shape
            R = H * Wd
        elif x.dim() == 3:
            B, C, R = x.shape
        elif x.dim() == 2:
            B, C = x.shape
            R = 1
        else:
            raise ValueError("expected 2/3/4-D input")

        NROW = B * C
        grid = (C,)
        _prelu_normalize_kernel[grid](x, w, out, NROW, R, BLOCK=1024)
        return out

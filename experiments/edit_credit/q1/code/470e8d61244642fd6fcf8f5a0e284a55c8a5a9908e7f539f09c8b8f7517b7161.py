import torch
import triton
import triton.language as tl


@triton.jit
def _stddiv_axis0_k(
    x_ptr,
    y_ptr,
    R,
    C,
    df,
    BLOCK_R: tl.constexpr,
):
    c = tl.program_id(0)
    rbase = tl.arange(0, BLOCK_R)
    for j in range(0, R, BLOCK_R):
        r = j + rbase
        x = tl.load(x_ptr + r * C + c)
        xx = x * x
        sx = tl.sum(x)
        sxx = tl.sum(xx)
        e1 = sx / R
        e2 = sxx / R
        var = e2 - e1 * e1
        var = tl.where(var < 0.0, 0.0, var)
        var = var * (R / df)
        std = tl.sqrt(var)
        recip = 1.0 / std
        tl.store(y_ptr + r * C + c, x * recip)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        df = float(R - 1) if self.unbiased else float(R)
        y = torch.empty_like(x)
        _stddiv_axis0_k[(C,)](x, y, R, C, df, BLOCK_R=64)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_eval_xor_kernel(X, W, B, OTHER, RM, RV, OUT,
                          HW, eps,
                          BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    c = tile // HW
    hw = tile - c * HW
    base = tile * BLOCK
    offs = tl.arange(0, BLOCK)

    x = tl.load(X + base + offs)
    w = tl.load(W + c)
    b = tl.load(B + c)
    oth = tl.load(OTHER + base + offs)
    rm = tl.load(RM + c)
    rv = tl.load(RV + c)

    rstd = 1.0 / tl.sqrt(rv + eps)
    y = (x - rm) * rstd * w + b
    out = (y.to(tl.int32) ^ oth.to(tl.int32)).to(tl.float32)
    tl.store(OUT + base + offs, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        bn = self.batch_norm
        N = x.shape[2] * x.shape[3]
        C = x.shape[1]
        grid = (C * N,)
        _bn2d_eval_xor_kernel[grid](
            x,
            bn.weight,
            bn.bias,
            self.other,
            bn.running_mean,
            bn.running_var,
            out,
            N, bn.eps,
            BLOCK=triton.next_power_of_2(N),
        )
        return out

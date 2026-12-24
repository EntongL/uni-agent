import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_eval_xor_kernel(X, W, B, OTHER, RM, RV, OUT,
                          C, HW, N, eps,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    n_tiles = C * HW
    offs = tl.arange(0, BLOCK)

    for tile in range(pid, n_tiles, npg):
        c = tile // HW
        hw = tile % HW
        base = c * HW + hw
        m = offs < N
        x = tl.load(X + base + offs, mask=m)
        w = tl.load(W + c + offs, mask=m)
        b = tl.load(B + c + offs, mask=m)
        oth = tl.load(OTHER + base + offs, mask=m)
        rm = tl.load(RM + c, mask=m)
        rv = tl.load(RV + c, mask=m)
        rstd = 1.0 / tl.sqrt(rv + eps)
        y = (x - rm) * rstd * w + b
        out = (y.to(tl.int32) ^ oth.to(tl.int32)).to(tl.float32)
        tl.store(OUT + base + offs, out, mask=m)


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
        HW = N
        _bn2d_eval_xor_kernel[(256,)](
            x,
            bn.weight,
            bn.bias,
            self.other,
            bn.running_mean,
            bn.running_var,
            out,
            C, HW, N, bn.eps,
            BLOCK=triton.next_power_of_2(N),
        )
        return out

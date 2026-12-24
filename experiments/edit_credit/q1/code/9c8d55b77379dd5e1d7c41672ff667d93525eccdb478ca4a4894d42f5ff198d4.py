import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_kernel(X, W, B, RM, RV, OTHER, OUT,
                       N, H, Wd,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = pid // (H * Wd)
    hw = pid % (H * Wd)

    base = c * H * Wd
    offs = tl.arange(0, BLOCK)

    x = tl.load(X + base + hw + offs, mask=offs < N)
    w = tl.load(W + c + offs)
    b = tl.load(B + c + offs)
    rm = tl.load(RM + c + offs)
    rv = tl.load(RV + c + offs)
    oth = tl.load(OTHER + base + hw + offs, mask=offs < N)

    # training mode: use batch statistics
    xmean = tl.sum(x, axis=0) / N
    xc = x - xmean
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    # update running stats (in-place)
    tl.store(RM + c + offs, rm * 0.9 + 0.1 * xmean, mask=offs < N)
    tl.store(RV + c + offs, rv * 0.9 + 0.1 * N / (N - 1) * var, mask=offs < N)

    y = xc * rstd * w + b
    yi = y.to(tl.int32)
    oi = oth.to(tl.int32)
    out = (yi ^ oi).to(tl.float32)
    tl.store(OUT + base + hw + offs, out, mask=offs < N)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[2] * x.shape[3]
        C = x.shape[1]
        HW = N
        grid = (C * HW,)
        _bn2d_train_kernel[grid](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.other,
            out,
            N, HW, N,
            BLOCK=triton.next_power_of_2(N),
        )
        return out

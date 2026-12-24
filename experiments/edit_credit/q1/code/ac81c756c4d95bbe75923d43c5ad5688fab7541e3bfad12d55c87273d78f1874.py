import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_kernel(X, W, B, OTHER, OUT,
                       N, C, HW,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    n_tiles = C * HW

    xmean = tl.zeros([BLOCK], dtype=tl.float32)
    xsumsq = tl.zeros([BLOCK], dtype=tl.float32)
    offs = tl.arange(0, BLOCK)

    for tile in range(pid, n_tiles, npg):
        c = tile // HW
        hw = tile % HW
        base = c * HW + hw
        x = tl.load(X + base + offs, mask=offs < N)
        xmean += tl.sum(x, axis=0)
        xsumsq += tl.sum(x * x, axis=0)

    xmean = xmean / N
    var = xsumsq / N - xmean * xmean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    for tile in range(pid, n_tiles, npg):
        c = tile // HW
        hw = tile % HW
        base = c * HW + hw
        x = tl.load(X + base + offs, mask=offs < N)
        w = tl.load(W + c + offs)
        b = tl.load(B + c + offs)
        oth = tl.load(OTHER + base + offs, mask=offs < N)

        y = (x - xmean) * rstd * w + b
        out = (y.to(tl.int32) ^ oth.to(tl.int32)).to(tl.float32)
        tl.store(OUT + base + offs, out, mask=offs < N)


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
        _bn2d_train_kernel[(256,)](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.other,
            out,
            N, C, HW,
            BLOCK=triton.next_power_of_2(N),
        )
        return out

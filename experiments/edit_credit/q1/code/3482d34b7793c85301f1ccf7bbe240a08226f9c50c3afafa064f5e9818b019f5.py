import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_train_xor_kernel(X, W, B, OTHER, OUT,
                           N, C, HW, eps,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    n_tiles = C * HW

    # Pass 1: per-channel batch statistics (mean and sum of squares).
    ssum = tl.zeros([BLOCK], dtype=tl.float32)
    ssumsq = tl.zeros([BLOCK], dtype=tl.float32)
    for t in range(pid, n_tiles, npg):
        c = t // HW
        x = tl.load(X + t * BLOCK + offs)
        ssum += tl.sum(x, axis=0)
        ssumsq += tl.sum(x * x, axis=0)

    mean = ssum / N
    var = ssumsq / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize with batch stats and xor with `other`.
    for t in range(pid, n_tiles, npg):
        c = t // HW
        x = tl.load(X + t * BLOCK + offs)
        w = tl.load(W + c)
        b = tl.load(B + c)
        oth = tl.load(OTHER + t * BLOCK + offs)
        y = (x - mean) * rstd * w + b
        out = (y.to(tl.int32) ^ oth.to(tl.int32)).to(tl.float32)
        tl.store(OUT + t * BLOCK + offs, out)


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
        _bn2d_train_xor_kernel[(256,)](
            x,
            bn.weight,
            bn.bias,
            self.other,
            out,
            N, C, HW, bn.eps,
            BLOCK=triton.next_power_of_2(N),
        )
        return out

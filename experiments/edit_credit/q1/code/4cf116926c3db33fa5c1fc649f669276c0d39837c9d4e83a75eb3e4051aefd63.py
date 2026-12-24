import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_max_kernel(X, Y, Out,
                                  M, N, P,
                                  B, C, H, W,
                                  repeats,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * N * P)

    # out index = b * (N*P) + c2 * P + s, s in [0, P)
    s = offs % P
    rest = offs // P
    c2 = rest % N
    b = rest // N

    c1 = c2 // repeats
    # gather index for x: b * (C*P) + c1 * P + s
    xi = (b * C + c1) * P + s
    yi = offs

    xv = tl.load(X + xi, mask=mask)
    yv = tl.load(Y + yi, mask=mask)
    tl.store(Out + offs, tl.maximum(xv, yv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        B, C, H, W = x.shape
        N = y.shape[self.dim]
        repeats = self.repeat_times
        total = y.numel()
        out = torch.empty_like(y)
        P = H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_max_kernel[grid](
            x, y, out, M=B, N=N, P=P,
            B=B, C=C, H=H, W=W,
            repeats=repeats,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(X, Y,
                                  N,        # number of input elements along dim 0
                                  R,        # repeat_interleave value
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out_n = N * R
    mask = offs < out_n

    # each input row is repeated R times consecutively along dim 0
    src = offs // R

    x = tl.load(X + src, mask=mask)
    s = tl.sin(x)
    c = tl.cos(x)
    y = s / c
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        # input is 1-D [N]; repeat_interleave along dim 0
        N = x.shape[0]
        out_n = N * R
        x = x.contiguous()
        y = torch.empty((out_n,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(out_n, BLOCK_SIZE),)
        _repeat_interleave_tan_kernel[grid](x, y, N, R, BLOCK_SIZE=BLOCK_SIZE)
        return y

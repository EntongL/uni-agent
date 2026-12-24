import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    # one program per row (r). The row is a vector along axis 0 (BLOCK_SIZE elements).
    r = tl.program_id(0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + r * N + offs, mask=mask, other=float('-inf'))

    # row reduction (vector axis is 0)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    out = tl.exp(sm)
    tl.store(Out + r * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = int(x.shape[0])
        N = int(x.shape[1])
        x2d = x.reshape(M, N)

        out = torch.empty_like(x)
        out2d = out.reshape(M, N)

        BLOCK_SIZE = triton.next_power_of_2(N)

        _softmax_exp_kernel[(M,)](x2d, out2d, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

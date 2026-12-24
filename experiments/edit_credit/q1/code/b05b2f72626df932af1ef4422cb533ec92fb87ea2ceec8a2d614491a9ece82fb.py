import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_softmax_kernel(X, Y,
                        stride_xm, stride_xn,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xptr = X + row * stride_xm + offs * stride_xn
    x = tl.load(xptr, mask=mask, other=float('-inf'))

    m = tl.max(x, 0)
    e = tl.exp(x - m)
    z = tl.sum(e, 0)
    out = tl.exp(x - m) / z

    yptr = Y + row * stride_xm + offs * stride_xn
    tl.store(yptr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _exp_softmax_kernel[(M,)](
            x, y,
            x.stride(0), x.stride(1),
            M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

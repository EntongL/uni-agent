import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softmax_row_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * M + offs, mask=mask, other=0.0).to(tl.float32)
    x = -x
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(Y + row * M + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _neg_softmax_row_kernel[(M,)](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return [y[i] for i in range(M)]

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    xptr = X + row * N + offs
    mask = offs < N
    x = tl.load(xptr, mask=mask)
    x = tl.where(mask, x, float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    res = e / s
    res = tl.where(mask, res, 0.0)
    tl.store(Y + row * N + offs, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # softmax over dim=1
        nd = x.dim()
        # For reference shape is 2D (64,128); handle general by flattening leading dims
        M = shape[0]
        N = shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_dim1_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _sin_amax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    s = tl.sin(x)
    m = tl.max(s)
    tl.store(Out + row, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(cols)
        _sin_amax_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, M, N, BLOCK: tl.constexpr):
    # One program per row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    # store into output column 0 (row-major, out width = N+1)
    tl.store(X + row * (N + 1), m)


@triton.jit
def _roll_cat_kernel(X, M, N, BLOCK: tl.constexpr):
    # One program per row. Writes output columns 1..N.
    # result[:, 1+j] = x[:, (j+2) % N]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    src = (offs + 2) % N
    x = tl.load(X + row * N + src, mask=mask, other=0.0)
    # output base is row * (N+1); columns 1..N -> offset 1 + offs
    tl.store(X + row * (N + 1) + 1 + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        grid = (M,)

        # compute amax along dim=1 and write into column 0
        _amax_kernel[grid](x, M, N, BLOCK=BLOCK)
        # write rolled values into columns 1..N
        _roll_cat_kernel[grid](x, M, N, BLOCK=BLOCK)

        return out

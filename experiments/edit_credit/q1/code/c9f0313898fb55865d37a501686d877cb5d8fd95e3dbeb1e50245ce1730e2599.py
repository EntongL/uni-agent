import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # One program per row. OUT has width N+1.
    # OUT[row, 0]     = amax over x[row, :]
    # OUT[row, 1+j]   = rolled[row, j] = x[row, (j-2) % N]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    tl.store(OUT + row * (N + 1), m)

    # src = (j-2) % N, computed without negative modulo:
    # j>=2 -> j-2 ; j<2 -> j + N - 2
    src = tl.where(offs >= 2, offs - 2, offs + N - 2)
    xr = tl.load(X + row * N + src, mask=mask, other=0.0)
    tl.store(OUT + row * (N + 1) + 1 + offs, xr, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        grid = (M,)

        _amax_roll_cat_kernel[grid](x, out, N, BLOCK=BLOCK)

        return out

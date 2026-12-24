import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # One program per row. OUT width = N+1, column 0 = row amax.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    tl.store(OUT + row * (N + 1), m)


@triton.jit
def _roll_cat_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # One program per row. Writes output columns 1..N.
    # result[:, 1+j] = rolled[:, j] = x[:, (j-2) % N]
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    src = (offs - 2) % N
    x = tl.load(X + row * N + src, mask=mask, other=0.0)
    tl.store(OUT + row * (N + 1) + 1 + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)

        BLOCK = triton.next_power_of_2(N)
        grid = (M,)

        _amax_kernel[grid](x, out, N, BLOCK=BLOCK)
        _roll_cat_kernel[grid](x, out, N, BLOCK=BLOCK)

        return out

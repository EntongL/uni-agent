import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= tl.num_programs(0):
        return
    # loop over row tiles: each row is N elements along dim=1
    num_rows = tl.num_programs(0)  # not rows; recompute
    # We launch a grid of programs; each program handles one row.
    # grid = number of rows = N
    # X is 2D [N, N] conceptually flattened: row pid covers columns 0..N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = X + pid * N
    vals = tl.load(base + offs, mask=mask, other=0.0)
    csum = tl.cumsum(vals, axis=0)
    # mish: x * tanh(softplus(x)) ; softplus = log1p(exp(x))
    sp = tl.log(1.0 + tl.exp(csum))
    out = csum * tl.math.tanh(sp)
    tl.store(Out + pid * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # dim=1 cumsum: reshape so dim=1 is the last axis, others flattened to rows
        # x shape [b, n, ...]; cumsum along axis 1.
        # We treat each (batch, trailing-index) as a row of length n.
        n = shape[1]
        rows = x.numel() // n
        x2 = x.view(rows, n)
        out = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(n)
        _cumsum_mish_kernel[(rows,)](x2, out, n, BLOCK=BLOCK, num_warps=8)
        return out.view(shape)

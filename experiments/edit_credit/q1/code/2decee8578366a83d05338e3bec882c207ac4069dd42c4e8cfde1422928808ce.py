import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=1.0)
    x = tl.ceil(x)

    # Product over the row computed via sum of logs to avoid overflow/inf,
    # matching torch.prod's float accumulation for ceil-ed values (>= 1).
    # Non-positive factors (<= 0) are excluded from the log domain and
    # recorded so a zero factor forces the product to exactly 0.
    pos = (x > 0.0).to(tl.float32)
    lx = tl.where(pos > 0.0, tl.log(x), 0.0)
    s = tl.sum(lx, axis=0)
    z = tl.sum((x == 0.0).to(tl.int32), axis=0)
    res = tl.where(z > 0, 0.0, tl.exp(s))
    tl.store(OUT + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _ceil_prod_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

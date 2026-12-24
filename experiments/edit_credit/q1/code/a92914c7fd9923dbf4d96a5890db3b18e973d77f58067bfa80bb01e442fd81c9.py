import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow2_2d(X, Y, OUT, M, N, SDIM, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    MN = M * N
    total = 2 * MN
    mask = offs < total
    o = offs

    if SDIM == 0:
        # out shape (2, M, N), strides (MN, N, 1)
        s = o // MN
        r = o % MN
        i = r // N
        j = r % N
        xo = i * N + j
        xsq = tl.where(s == 0, tl.load(X + xo, mask=mask), 0.0)
        ysq = tl.where(s == 1, tl.load(Y + xo, mask=mask), 0.0)
        val = tl.where(s == 0, xsq, ysq)
        val = tl.where(mask, val, 0.0)
        tl.store(OUT + o, val * val, mask=mask)
    elif SDIM == 1:
        # out shape (M, 2, N), strides (2N, N, 1)
        i = o // (2 * N)
        r = o % (2 * N)
        s = r // N
        j = r % N
        xo = i * N + j
        xsq = tl.where(s == 0, tl.load(X + xo, mask=mask), 0.0)
        ysq = tl.where(s == 1, tl.load(Y + xo, mask=mask), 0.0)
        val = tl.where(s == 0, xsq, ysq)
        val = tl.where(mask, val, 0.0)
        tl.store(OUT + o, val * val, mask=mask)
    else:
        # out shape (M, N, 2), strides (2N, 2, 1)
        ij = o // 2
        s = o % 2
        i = ij // N
        j = ij % N
        xo = i * N + j
        xsq = tl.where(s == 0, tl.load(X + xo, mask=mask), 0.0)
        ysq = tl.where(s == 1, tl.load(Y + xo, mask=mask), 0.0)
        val = tl.where(s == 0, xsq, ysq)
        val = tl.where(mask, val, 0.0)
        tl.store(OUT + o, val * val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        dim = self.dim
        M, N = x.shape
        if dim == 0:
            out_shape = (2, M, N)
        elif dim == 1:
            out_shape = (M, 2, N)
        else:
            out_shape = (M, N, 2)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _stack_pow2_2d[grid](x, y, out, M, N, dim, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _prod_vec(vals):
    # product of a 1D vector via exp(sum(log)) with sign handling.
    # vals must already be neutralized to 1.0 on inactive lanes.
    sign = tl.sign(vals)
    s = tl.sum(sign, 0)
    neg = tl.where(s < 0, -1.0, 1.0)
    mag = tl.exp(tl.sum(tl.log(tl.abs(vals)), 0))
    return neg * mag


@triton.jit
def _prod_dim2_tril(X, Out, NCOL, R1, D0, D1, TILE: tl.constexpr):
    # X contiguous (R0, R1, K); prod over last dim -> (R0, R1); then tril
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = tl.arange(0, TILE)
    mask = offs < NCOL
    ptrs = X + (row * R1 + col) * NCOL + offs
    vals = tl.load(ptrs, mask=mask, other=1.0)
    vals = tl.where(mask, vals, 1.0)
    p = _prod_vec(vals)
    tl.store(Out + row * D0 + col * D1, tl.where(row >= col, p, 0.0))


@triton.jit
def _prod_dim1_tril(X, Out, R0, R1, R2, D0, D1, TILE: tl.constexpr):
    # X contiguous (R0, R1, R2); prod over dim1 -> (R0, R2); then tril
    row = tl.program_id(0)   # i in [0,R0)
    col = tl.program_id(1)   # ell in [0,R2)
    offs = tl.arange(0, TILE)
    mask = offs < R1
    ptrs = X + (row * R1 + offs) * R2 + col
    vals = tl.load(ptrs, mask=mask, other=1.0)
    vals = tl.where(mask, vals, 1.0)
    p = _prod_vec(vals)
    tl.store(Out + row * D0 + col * D1, tl.where(row >= col, p, 0.0))


@triton.jit
def _prod_dim0_tril(X, Out, R0, R1, R2, D0, D1, TILE: tl.constexpr):
    # X contiguous (R0, R1, R2); prod over dim0 -> (R1, R2); then tril
    row = tl.program_id(0)   # j in [0,R1)
    col = tl.program_id(1)   # ell in [0,R2)
    offs = tl.arange(0, TILE)
    mask = offs < R0
    ptrs = X + (offs * R1 + row) * R2 + col
    vals = tl.load(ptrs, mask=mask, other=1.0)
    vals = tl.where(mask, vals, 1.0)
    p = _prod_vec(vals)
    tl.store(Out + row * D0 + col * D1, tl.where(row >= col, p, 0.0))


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        R0, R1, R2 = x.shape[0], x.shape[1], x.shape[2]

        if dim == 0:
            P0, P1 = R1, R2
        elif dim == 1:
            P0, P1 = R0, R2
        else:
            P0, P1 = R0, R1

        out = torch.empty((P0, P1), dtype=x.dtype, device=x.device)
        D0, D1 = P1, 1

        if dim == 2:
            K = R2
            _prod_dim2_tril[(P0, P1)](x, out, K, R1, D0, D1,
                                      TILE=_next_pow2(K))
        elif dim == 1:
            _prod_dim1_tril[(P0, P1)](x, out, R0, R1, R2, D0, D1,
                                      TILE=_next_pow2(R1))
        else:
            _prod_dim0_tril[(P0, P1)](x, out, R0, R1, R2, D0, D1,
                                      TILE=_next_pow2(R0))
        return out

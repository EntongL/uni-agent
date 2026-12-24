import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_2d(X, Y, M, N,
                     BM: tl.constexpr, BN: tl.constexpr):
    # 2D-tiled inclusive prefix product along dim 0.
    # pm tiles the leading (sequential) dim in blocks of BM rows;
    # pn tiles the independent trailing dim in blocks of BN cols.
    pm = tl.program_id(0)
    pn = tl.program_id(1)

    m0 = pm * BM
    n0 = pn * BN

    offs_n = n0 + tl.arange(0, BN)
    nmask = offs_n < N

    # carry = product of every element strictly above this row-block, per column.
    carry = tl.full((BN,), 1.0, dtype=X.dtype.element_ty)
    for rb in tl.range(0, pm, 1):
        rm = rb * BM + tl.arange(0, BM)
        blk = tl.load(X + rm[:, None] * N + offs_n[None, :],
                      mask=(rm < M)[:, None] & nmask[None, :])
        rowprod = tl.prod(blk, axis=0)
        carry = carry * rowprod

    # inclusive scan within this row-block: out[m0+k] = carry * prod_{t<=k} x[m0+t]
    acc = carry  # shape (BN,)
    for k in tl.range(0, BM, 1):
        rk = m0 + k
        ok = rk < M
        xrow = tl.load(X + rk * N + offs_n, mask=ok & nmask)
        acc = acc * xrow
        tl.store(Y + rk * N + offs_n, acc, mask=ok & nmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            x2 = x.view(-1, 1)
            was1d = True
        else:
            x2 = x
            was1d = False
        M = x2.shape[0]
        N = x2.shape[1]

        BM = min(16, triton.next_power_of_2(max(1, M)))
        BN = min(32, triton.next_power_of_2(max(1, N)))
        if BM == 0:
            BM = 1
        if BN == 0:
            BN = 1

        y = torch.empty_like(x2)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _cumprod_dim0_2d[grid](x2, y, M, N, BM=BM, BN=BN)

        if was1d:
            return y.view(-1)
        return y


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []

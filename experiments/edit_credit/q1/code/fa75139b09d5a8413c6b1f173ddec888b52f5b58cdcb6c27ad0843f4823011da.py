import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_tiles(
    x_ptr,
    elem_ptr,
    hits_ptr,
    N,
    E,
    x_sm,
    x_sn,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.program_id(1)
    n0 = c * BLOCK_N
    ji = n0 + tl.arange(0, BLOCK_N)
    jm = ji < N

    xp = x_ptr + r * x_sm + ji * x_sn
    xv = tl.load(xp, mask=jm, other=float('nan'))

    res = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for e0 in range(0, E, BLOCK_E):
        ei = e0 + tl.arange(0, BLOCK_E)
        em = ei < E
        ev = tl.load(elem_ptr + ei, mask=em, other=float('nan'))
        eq = (xv[:, None] == ev[None, :]).to(tl.int32)
        hm = tl.max(eq, axis=1)
        res = res | hm

    tl.store(hits_ptr + r * N + ji, res, mask=jm)


@triton.jit
def _max_chunks(
    h_ptr,
    p_ptr,
    TOT,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid * BLK
    idx = s + tl.arange(0, BLK)
    m = idx < TOT
    v = tl.load(h_ptr + idx, mask=m, other=0)
    tl.store(p_ptr + pid, tl.max(v))


@triton.jit
def _max_all(
    p_ptr,
    o_ptr,
    NP,
    BLK: tl.constexpr,
):
    idx = tl.arange(0, BLK)
    m = idx < NP
    v = tl.load(p_ptr + idx, mask=m, other=0)
    tl.store(o_ptr, tl.max(v))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        M, N = x.shape
        E = elements.shape[0]
        dev = x.device
        tot = M * N

        xc = x.contiguous()
        ec = elements.contiguous()

        BN = 64
        BE = 32
        NR = triton.cdiv(N, BN)

        hits = torch.empty(tot, dtype=torch.int32, device=dev)
        _isin_tiles[(M, NR)](
            xc, ec, hits,
            N, E, xc.stride(0), xc.stride(1),
            BLOCK_N=BN, BLOCK_E=BE,
        )

        CB = 512
        nc = triton.cdiv(tot, CB)
        parts = torch.empty(nc, dtype=torch.int32, device=dev)
        _max_chunks[(nc,)](
            hits, parts, tot,
            BLK=CB,
        )

        fin = torch.empty(1, dtype=torch.int32, device=dev)
        FB = triton.next_power_of_2(nc)
        if FB < 16:
            FB = 16
        _max_all[(1,)](
            parts, fin, nc,
            BLK=FB,
        )

        return fin.reshape(()).to(torch.bool)

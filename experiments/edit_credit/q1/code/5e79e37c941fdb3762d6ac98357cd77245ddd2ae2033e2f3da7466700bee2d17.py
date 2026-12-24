import torch
import triton
import triton.language as tl


@triton.jit
def _two_gemm_bias_scale_cat(
    Xp, W1p, B1p, W2p, B2p, Op,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    NP1 = tl.cdiv(N1, BN)
    NP2 = tl.cdiv(N2, BN)

    if pid < NP1:
        # linear1 tile
        pn = pid
        rm = tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm < M
        nm = rn < N1
        acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
        for k0 in range(0, K, BK):
            km = (k0 + rk) < K
            xt = tl.load(Xp + rm[:, None] * K + (k0 + rk)[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            wt = tl.load(W1p + rn[:, None] * K + (k0 + rk)[None, :], mask=nm[:, None] & km[None, :], other=0.0)
            acc += tl.dot(xt, tl.trans(wt))
        bv = tl.load(B1p + rn, mask=nm, other=0.0)
        acc += bv[None, :]
        acc = acc * 2.0
        om = mm[:, None] & nm[None, :]
        tl.store(Op + rm[:, None] * (N1 + N2) + rn[None, :], acc, mask=om)
    else:
        # linear2 tile
        pn2 = pid - NP1
        rm = tl.arange(0, BM)
        rn = pn2 * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mm = rm < M
        nm = rn < N2
        acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
        for k0 in range(0, K, BK):
            km = (k0 + rk) < K
            xt = tl.load(Xp + rm[:, None] * K + (k0 + rk)[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            wt = tl.load(W2p + rn[:, None] * K + (k0 + rk)[None, :], mask=nm[:, None] & km[None, :], other=0.0)
            acc += tl.dot(xt, tl.trans(wt))
        bv = tl.load(B2p + rn, mask=nm, other=0.0)
        acc += bv[None, :]
        acc = acc * 2.0
        om = mm[:, None] & nm[None, :]
        tl.store(Op + rm[:, None] * (N1 + N2) + (N1 + rn)[None, :], acc, mask=om)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self._input_dim = input_dim
        self._output_dim1 = output_dim1
        self._output_dim2 = output_dim2

    def forward(self, x):
        M, K = x.shape
        N1 = self._output_dim1
        N2 = self._output_dim2
        Ntot = N1 + N2

        W1 = self.linear1.weight
        b1 = self.linear1.bias
        W2 = self.linear2.weight
        b2 = self.linear2.bias

        out = torch.empty((M, Ntot), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 32

        NP1 = triton.cdiv(N1, BN)
        NP2 = triton.cdiv(N2, BN)
        total_tiles = NP1 + NP2

        _two_gemm_bias_scale_cat[(total_tiles,)](
            x, W1, b1, W2, b2, out,
            M, N1, N2, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

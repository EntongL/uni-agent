import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_fused(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M, N1, N2, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Fused kernel: out = 2 * cat(x@W1^T+b1, x@W2^T+b2, dim=1)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    Ntot = N1 + N2
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mmask = rm < M
    nmask = rn < Ntot

    # Column ownership: rn < N1 => linear1, else linear2
    is1 = rn < N1
    r1 = tl.where(is1, rn, 0)
    r2 = tl.where(is1, 0, rn - N1)
    r2c = tl.where((rn >= N1) & (rn < Ntot), r2, 0)

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)

    kk = tl.arange(0, BK)
    for k0 in range(0, K, BK):
        kmask = (k0 + kk) < K
        # X tile [BM, BK]
        xv = tl.load(X_ptr + rm[:, None] * K + (k0 + kk)[None, :],
                     mask=mmask[:, None] & kmask[None, :], other=0.0)
        # W1 tile [BN, BK] - row r1 for is1 cols
        w1v = tl.load(W1_ptr + r1[:, None] * K + (k0 + kk)[None, :],
                      mask=is1[:, None] & kmask[None, :], other=0.0)
        # W2 tile [BN, BK] - row r2c for is2 cols
        w2v = tl.load(W2_ptr + r2c[:, None] * K + (k0 + kk)[None, :],
                      mask=(~is1 & nmask)[:, None] & kmask[None, :], other=0.0)
        wt = tl.where(is1[:, None], w1v, w2v)
        acc += tl.dot(xv, tl.trans(wt))

    # Biases
    bv1 = tl.load(B1_ptr + r1, mask=is1, other=0.0)
    bv2 = tl.load(B2_ptr + r2c, mask=(~is1) & nmask, other=0.0)
    bias = tl.where(is1, bv1, bv2)
    acc += bias[None, :]
    acc = acc * 2.0

    omask = mmask[:, None] & nmask[None, :]
    tl.store(Out_ptr + rm[:, None] * Ntot + rn[None, :], acc, mask=omask)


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
        BK = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(Ntot, BN))
        _linear_cat_add_fused[grid](
            x, W1, b1, W2, b2, out,
            M, N1, N2, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

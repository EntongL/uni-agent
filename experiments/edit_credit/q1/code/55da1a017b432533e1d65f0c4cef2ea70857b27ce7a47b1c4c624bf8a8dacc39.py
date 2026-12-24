import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(Xp, Op, R, C, L, Roff, Coff, Loff,
               BM: tl.constexpr, BN: tl.constexpr):
    # A shape (R, C).  out = transpose(A, Roff, Coff) then cumsum over Loff.
    # In the canonical 2D transpose(0,1)+cumsum(1) case:
    #   Roff=0, Coff=1, Loff=1, L=C.
    # out[i, j] = sum_{k=0..j} A[k, i]   (out shape (C, R))
    pid_i = tl.program_id(0)   # over C (output rows)
    pid_j = tl.program_id(1)   # over R (output cols)
    i0 = pid_i * BN
    j0 = pid_j * BM
    i = i0 + tl.arange(0, BN)
    j = j0 + tl.arange(0, BM)
    i_mask = i < C
    j_mask = j < R
    k = tl.arange(0, BM)  # BM == R (full row length)
    k_mask = k < R
    load_mask = (k_mask[:, None]) & (i_mask[None, :])
    xk = tl.load(Xp + k[:, None] * C + i[None, :], mask=load_mask, other=0.0)  # (R, BN)
    c = tl.cumsum(xk, axis=0)  # (R, BN): c[m, i] = sum_{k<=m} A[k, i]
    out = tl.trans(c)  # (BN, R)
    store_mask = (i_mask[:, None]) & (j_mask[None, :])
    tl.store(Op + i[:, None] * R + j[None, :], out, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2 and self.dim1 == 0 and self.dim2 == 1:
            M, N = x.shape
            BM = triton.next_power_of_2(M)
            BN = 32
            out = torch.empty((N, M), dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
            _tc_kernel[(grid,)](x, out, M, N, N, 0, 1, 1, BM=BM, BN=BN)
            return out
        # general fallback (correct by construction)
        xt = torch.transpose(x, self.dim1, self.dim2)
        return torch.cumsum(xt, dim=self.dim2)

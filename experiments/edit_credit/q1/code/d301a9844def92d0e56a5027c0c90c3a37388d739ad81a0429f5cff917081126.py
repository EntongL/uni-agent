import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_to_bmap(X, B, M, N, BLOCK_SIZE: tl.constexpr):
    # Pass 1: B[i, j] = (relu(x)[i, j] != 0)  <=>  x[i, j] > 0.  Coalesced.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    mi = pid_i * BLOCK_SIZE + offs
    mj = pid_j * BLOCK_SIZE + offs
    mask = (mi[:, None] < M) & (mj[None, :] < N)
    x = tl.load(X + mi[:, None] * N + mj[None, :], mask=mask, other=0.0)
    b = x > 0.0
    tl.store(B + mi[:, None] * N + mj[None, :], b, mask=mask)


@triton.jit
def _or_with_transpose(B, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # Pass 2: out[i, j] = B[i, j] OR B[j, i].
    # Load a coalesced BLOCK x BLOCK tile of B, in-register transpose the
    # matching sub-tile, OR.  Avoids strided pointer gathers.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    i0 = pid_i * BLOCK_SIZE
    j0 = pid_j * BLOCK_SIZE
    mi = i0 + offs
    mj = j0 + offs

    # forward tile B[mi, mj]
    mask_f = (mi[:, None] < M) & (mj[None, :] < N)
    bf = tl.load(B + mi[:, None] * N + mj[None, :], mask=mask_f, other=False)

    # we need B[mj, mi] for output position (mi, mj).
    # Load the source region rows mj, cols mi as a coalesced tile, then
    # in-register transpose to align to (mi, mj) layout.
    # src tile S[a, b] = B[mj[a], mi[b]]; we want T[mi_idx, mj_idx] = B[mj[mj_idx], mi[mi_idx]].
    # Load S with row index = mj, col index = mi:
    mask_s = (mj[:, None] < M) & (mi[None, :] < N)
    S = tl.load(B + mj[:, None] * N + mi[None, :], mask=mask_s, other=False)
    # S[r, c] = B[mj[r], mi[c]]. We want value at output (mi[p], mj[q]) = B[mj[q], mi[p]] = S[q, p].
    # So OUT_tile[p, q] = S[q, p] = trans(S)[p, q].
    ST = tl.trans(S)
    bt = ST

    res = bf | bt
    out_ptr = OUT + mi[:, None] * N + mj[None, :]
    tl.store(out_ptr, res, mask=mask_f)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        dev = x.device
        B = torch.empty((M, N), device=dev, dtype=torch.bool)
        out = torch.empty((M, N), device=dev, dtype=torch.bool)

        BLOCK_SIZE = 32
        g1 = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_to_bmap[g1](x, B, M, N, BLOCK_SIZE=BLOCK_SIZE)
        g2 = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _or_with_transpose[g2](B, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

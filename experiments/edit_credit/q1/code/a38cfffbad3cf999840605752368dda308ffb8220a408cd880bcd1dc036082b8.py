import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = (relu(x)[i, j] != 0) OR (relu(x)[j, i] != 0)
    #            <=> (x[i, j] > 0)        OR (x[j, i] > 0)
    #
    # Output tile is indexed by (mi, mj) = (row, col) of OUT.
    #   term1[p, q] = x[mi[p], mj[q]] > 0
    #   term2[p, q] = x[mj[q], mi[p]] > 0
    # Load term2's source as a coalesced row-major tile S[r, c] = x[mj[r], mi[c]],
    # then term2[p, q] = S[q, p] = tl.trans(S)[p, q].
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    i0 = pid_i * BLOCK_SIZE
    j0 = pid_j * BLOCK_SIZE
    mi = i0 + offs
    mj = j0 + offs

    mask_f = (mi[:, None] < M) & (mj[None, :] < N)
    xf = tl.load(X + mi[:, None] * N + mj[None, :], mask=mask_f, other=0.0)
    b_f = xf > 0.0

    # S[r, c] = x[mj[r], mi[c]] : rows drawn from mj, cols drawn from mi (coalesced).
    mask_s = (mj[:, None] < M) & (mi[None, :] < N)
    S = tl.load(X + mj[:, None] * N + mi[None, :], mask=mask_s, other=0.0)
    b_s = S > 0.0
    b_t = tl.trans(b_s)  # b_t[p, q] = b_s[q, p] = x[mj[q], mi[p]] > 0

    res = b_f | b_t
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
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_or_transpose[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

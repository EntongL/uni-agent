import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_tile(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # Tiled elementwise: out[i, j] = (relu(x)[i, j] != 0) OR (relu(x)[j, i] != 0)
    # relu(x) != 0  <=>  x > 0
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)
    i0 = pid_i * BLOCK_SIZE
    j0 = pid_j * BLOCK_SIZE

    mi = i0 + offs  # output row index
    mj = j0 + offs  # output col index

    # forward tile x[mi, mj]
    mask_f = (mi[:, None] < M) & (mj[None, :] < N)
    xf = tl.load(X + mi[:, None] * N + mj[None, :], mask=mask_f, other=0.0)

    # transpose tile x[mj, mi]  (i.e. x^T[mi, mj])
    mask_t = (mj[:, None] < M) & (mi[None, :] < N)
    xt = tl.load(X + mj[:, None] * N + mi[None, :], mask=mask_t, other=0.0)

    nz_f = xf > 0.0
    nz_t = xt > 0.0
    res = nz_f | nz_t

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
        _relu_or_transpose_tile[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

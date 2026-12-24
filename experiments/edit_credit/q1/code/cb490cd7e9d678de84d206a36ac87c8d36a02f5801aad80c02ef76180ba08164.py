import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # X is contiguous (M, N), dtype fp32.
    # out[i, j] = (X[i, j] > 0) OR (X[j, i] > 0)   [relu then logical_or with transpose]
    # For the square forward case M == N == 128.
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)

    # Diagonal block (i, j): rows pid_i, cols pid_j
    i0 = pid_i * BLOCK_SIZE
    j0 = pid_j * BLOCK_SIZE

    # mask for forward tile rows/cols within M/N
    mi = i0 + offs
    mj = j0 + offs

    row_ok_f = mi < M
    col_ok_f = mj < N
    mask_f = row_ok_f[:, None] & col_ok_f[None, :]

    # transpose tile (j, i): rows j0, cols i0
    row_ok_t = mj < M
    col_ok_t = mi < N
    mask_t = row_ok_t[:, None] & col_ok_t[None, :]

    ptr_f = X + mi[:, None] * N + mj[None, :]
    ptr_t = X + mj[:, None] * N + mi[None, :]

    xf = tl.load(ptr_f, mask=mask_f, other=0.0)
    xt = tl.load(ptr_t, mask=mask_t, other=0.0)

    # relu: values >= 0. relu(0)=0 -> False. negative -> relu 0 -> False.
    nz_f = xf > 0.0
    nz_t = xt > 0.0

    res = nz_f | nz_t

    out_off = mi[:, None] * N + mj[None, :]
    out_ptr = OUT + out_off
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

        BLOCK_SIZE = 128
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _relu_or_transpose_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

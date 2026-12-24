import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     N, M, P,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    # torch.rot90(mask, k=1, dims=(1,2)):  out[b, m, n, q] = X[b, q, n, m]
    # load a transposed 2D tile: rows = q (source axis1), cols = n (source axis3)
    q = m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + b * N * M * P \
        + q[:, None] * M * P \
        + n_off[None, :] * P \
        + m

    m_ok = q < M
    n_ok = n_off < N
    mask = m_ok[:, None] & n_ok[None, :]

    val = tl.load(x_ptrs, mask=mask, other=0.0)
    gtv = val > threshold

    o_ptrs = OUT + b * M * N * P \
        + m * N * P \
        + n_off[:, None] * P \
        + q[None, :]

    tl.store(o_ptrs, gtv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, P = t.shape
        out = torch.empty((B, M, N, P), dtype=torch.bool, device=t.device)

        BLOCK_N = 8
        BLOCK_M = 8

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gt_rot90_kernel[grid](t, out, threshold, N, M, P,
                               BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out

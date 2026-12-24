import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_fmod_kernel(X, Y, Z, M, N, BLOCK: tl.constexpr):
    # X has length M, Y has length N.
    # meshgrid(x, y) -> xx[i,j] = X[i], yy[i,j] = Y[j]
    # z[i,j] = fmod(X[i], Y[j])
    pid = tl.program_id(0)
    offs_m = pid * BLOCK
    m_idx = offs_m + tl.arange(0, BLOCK)
    m_mask = m_idx < M
    x_vals = tl.load(X + m_idx, mask=m_mask, other=0)
    for n0 in range(0, N, BLOCK):
        n_idx = n0 + tl.arange(0, BLOCK)
        n_mask = n_idx < N
        y_vals = tl.load(Y + n_idx, mask=n_mask, other=0)
        xx = tl.broadcast_to(x_vals[:, None], (BLOCK, BLOCK))
        yy = tl.broadcast_to(y_vals[None, :], (BLOCK, BLOCK))
        q = (xx / yy).to(tl.int32).to(tl.float32)
        res = xx - q * yy
        z_idx = m_idx[:, None] * N + n_idx[None, :]
        tl.store(Z + z_idx, res, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        z = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK = 32
        grid = (triton.cdiv(M, BLOCK),)
        _meshgrid_fmod_kernel[grid](x, y, z, M, N, BLOCK=BLOCK)
        return z

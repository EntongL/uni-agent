import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(X, OUT, M, N, SHIFT,
                           BM: tl.constexpr, BN: tl.constexpr):
    # OUT has shape (N, M). OUT[i, j] = X[(j - SHIFT) % M, i]
    pid_i = tl.program_id(0)  # over N rows
    pid_j = tl.program_id(1)  # over M cols

    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)

    mask_i = offs_i < N
    mask_j = offs_j < M

    # source row index in X: (j - SHIFT) % M.
    # Triton/C integer % keeps the sign of the dividend, so wrap negatives.
    src_j = ((offs_j - SHIFT) % M + M) % M

    mask = mask_i[:, None] & mask_j[None, :]

    # X is (M, N). X[row, col] at row * N + col.
    # For tile (BM over i=col of X, BN over j=row of X):
    # val[m_i, n_j] = X[src_j[n_j], i[m_i]]
    row_idx = src_j[None, :].to(tl.int32) * N
    col_idx = offs_i[:, None].to(tl.int32)
    x_ptrs = X + row_idx + col_idx
    vals = tl.load(x_ptrs, mask=mask, other=0.0)

    out_ptrs = OUT + offs_i[:, None].to(tl.int32) * M + offs_j[None, :].to(tl.int32)
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _transpose_roll_kernel[grid](x, y, M, N, self.shift_size, BM=BM, BN=BN)
        return y

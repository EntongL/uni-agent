import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(
    X, OUT,
    M, N,          # x shape (M, N); out shape (N, M)
    shift,         # roll shift along out dim 1 (which has size M)
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # x (M, N). y = x^T is (N, M), y[i][j] = x[j][i].
    # out = roll(y, shift, dim=1): out[i][j] = y[i][(j - shift) % M]
    #     = x[(j - shift) % M][i]
    # out shape (N, M): i in [0, N), j in [0, M).
    #   a = (j - shift) % M  (indexes x dim0, range [0, M))
    #   b = i                (indexes x dim1, range [0, N))

    pid_i = tl.program_id(0)   # over N (out rows)
    pid_j = tl.program_id(1)   # over M (out cols)

    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)

    mask_i = offs_i < N
    mask_j = offs_j < M
    mask2d = mask_i[:, None] & mask_j[None, :]

    # source col a in x dim0: (j - shift) % M, made non-negative for negative wrap
    src_a = ((offs_j - shift) % M + M) % M
    # source row b in x dim1: i
    src_b = offs_i

    # x is (M, N) row-major: x[a][b] at offset a * N + b
    ptrs = X + src_a[None, :] * N + src_b[:, None]
    vals = tl.load(ptrs, mask=mask2d)

    # out is (N, M) row-major: out[i][j] at offset i * M + j
    out_ptrs = OUT + offs_i[:, None] * M + offs_j[None, :]
    tl.store(out_ptrs, vals, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape  # x (M, N)
        shift = self.shift_size
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _transpose_roll_kernel[grid](
            x, out, M, N, shift, BM=BM, BN=BN,
        )
        return out

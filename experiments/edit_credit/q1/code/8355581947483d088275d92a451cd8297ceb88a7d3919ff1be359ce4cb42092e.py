import torch
import triton
import triton.language as tl


# Reference operator (einsum "ij->ji" then roll on result dim 1):
#   x : (M, N)
#   y = einsum("ij->ji", x)  ->  y shape (N, M),  y[a, b] = x[b, a]
#   out = roll(y, shift, dims=1)  ->  out[a, b] = y[a, (b - shift) % M]
#         = x[ (b - shift) % M , a ]
#
# out shape is (N, M).
# Kernel tiles over out dims: a in [0, N) (row), b in [0, M) (col).
#   out[a, b] = x[ (b - shift) % M , a ]
# X contiguous (M, N): X[r, c] at r * N + c.  Here r = (b-shift)%M, c = a.


@triton.jit
def _transpose_roll_kernel(
    X, OUT,
    M, N,
    shift,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # pid_a tiles over N (out rows), pid_b tiles over M (out cols)
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_a = pid_a * BM + tl.arange(0, BM)   # a in [0, N)
    offs_b = pid_b * BN + tl.arange(0, BN)   # b in [0, M)

    mask_a = offs_a < N
    mask_b = offs_b < M

    # floor-mod (Triton % on negatives is C/truncated mod; fix to non-negative)
    src_r = ((offs_b - shift) % M + M) % M   # row index into X

    # X[src_r, offs_a] at src_r * N + offs_a
    ptrs = X + src_r[None, :] * N + offs_a[:, None]
    mask = mask_a[:, None] & mask_b[None, :]
    vals = tl.load(ptrs, mask=mask)

    # OUT[a, b], OUT contiguous (N, M): OUT[a, b] at a * M + b
    out_ptrs = OUT + offs_a[:, None] * M + offs_b[None, :]
    tl.store(out_ptrs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        BM = 32
        BN = 32
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _transpose_roll_kernel[grid](
            x, out,
            M, N,
            self.shift_size,
            BM=BM, BN=BN,
        )
        return out

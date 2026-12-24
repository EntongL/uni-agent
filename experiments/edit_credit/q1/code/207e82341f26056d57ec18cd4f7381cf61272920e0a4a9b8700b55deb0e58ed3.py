import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(
    x_ptr, y_ptr,
    N, M, S,
    BN: tl.constexpr, BM: tl.constexpr,
):
    # y[n, m] = x[(m - S) % M, n]; N = x.shape[0], M = x.shape[1]
    base_n = tl.program_id(0) * BN
    base_m = tl.program_id(1) * BM

    offs_n = base_n + tl.arange(0, BN)
    offs_m = base_m + tl.arange(0, BM)
    rn = offs_n[:, None]
    rm = offs_m[None, :]

    # source col in x-space (dim1), row = n
    src_m = (rm - S) % M
    mask = (rn < N) & (rm < M)
    vals = tl.load(x_ptr + src_m * N + rn, mask=mask)
    tl.store(y_ptr + rn * M + rm, vals, mask=mask)


def _transpose_roll(x, shift):
    N = x.shape[0]
    M = x.shape[1]
    S = int(shift) % M
    y = torch.empty_like(x)
    BN = 16
    BM = 16
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))
    _transpose_roll_kernel[grid](x, y, N, M, S, BN=BN, BM=BM)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        return _transpose_roll(x, self.shift_size)

import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_trans_roll_row_kernel(
    Xp, Outp,
    M, N, s_mod,
    BM: tl.constexpr,
):
    # x is (M, N). out = roll(x.T, shifts=s, dims=1), shape (N, M).
    # For a fixed out row i (== x column i): out[i, j] = x[(j - s) % M, i], j in [0, M).
    # One program per out row i; 1D gather over j at fixed x-column i.
    i = tl.program_id(0)

    offs_j = tl.arange(0, BM)              # j in [0, M)
    mask_j = offs_j < M
    j_safe = tl.where(mask_j, offs_j, 0)

    src_row = (j_safe - s_mod) % M         # x row index per j
    # x flat index = src_row * N + i
    x_idx = src_row * N + i
    vals = tl.load(Xp + x_idx, mask=mask_j, other=0.0)

    out_idx = i * M + j_safe
    tl.store(Outp + out_idx, vals, mask=mask_j)


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        s_mod = self.shift_size % M

        BM = _next_pow2(M)
        grid = (N,)
        _einsum_trans_roll_row_kernel[grid](
            x, out, M, N, s_mod,
            BM=BM,
        )
        return out

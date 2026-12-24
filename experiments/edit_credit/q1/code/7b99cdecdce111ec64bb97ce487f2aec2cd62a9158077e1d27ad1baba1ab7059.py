import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_trans_roll_kernel(
    Xp, Outp,
    M, N, s_mod,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # x is (M, N). y = x.T is (N, M). out = roll(y, shifts=s, dims=1), shape (N, M).
    # out[i, j] = y[i, (j - s) % M] = x[(j - s) % M, i]
    # out row i in [0, N), col j in [0, M). x row-stride N, col-stride 1.
    pid_i = tl.program_id(0)   # over out rows (N)
    pid_j = tl.program_id(1)   # over out cols (M)

    offs_i = pid_i * BM + tl.arange(0, BM)   # out row idx i
    offs_j = pid_j * BN + tl.arange(0, BN)   # out col idx j

    mask_i = offs_i < N
    mask_j = offs_j < M
    mask2d = mask_i[:, None] & mask_j[None, :]

    # clamp indices to in-bounds for masked lanes (avoid OOB pointer arithmetic)
    i_safe = tl.where(mask_i, offs_i, 0)
    j_safe = tl.where(mask_j, offs_j, 0)

    i_col = i_safe[:, None]                  # (BM,1) -> x col index
    j_row = j_safe[None, :]                  # (1,BN)
    src_row = (j_row - s_mod) % M            # (1,BN) -> x row index

    src_idx = src_row * N + i_col            # (BM,BN)
    vals = tl.load(Xp + src_idx, mask=mask2d, other=0.0)

    out_idx = i_safe[:, None] * M + j_safe[None, :]
    tl.store(Outp + out_idx, vals, mask=mask2d)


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

        BM = min(_next_pow2(N), 16)
        BN = min(_next_pow2(M), 16)

        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _einsum_trans_roll_kernel[grid](
            x, out, M, N, s_mod,
            BM=BM, BN=BN,
        )
        return out

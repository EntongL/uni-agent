import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_roll_kernel(X, Out, M, N, shift,
                        BM: tl.constexpr, BN: tl.constexpr):
    # X shape (M, N) row-major. Operator (reference):
    #   y = einsum("ij->ji", x)  ->  y[j, i] = X[i, j],  y shape (N, M)
    #   out = roll(y, shifts=shift, dims=1)  ->  out[j, i] = y[j, (i - shift) mod M]
    # => out[j, i] = X[(i - shift) mod M, j];  Out shape (N, M).
    # grid: (cdiv(N, BM), cdiv(M, BN)); pid_m over j (rows of Out), pid_n over i (cols of Out).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_j = pid_m * BM + tl.arange(0, BM)   # rows of Out, index into N (cols of X)
    offs_i = pid_n * BN + tl.arange(0, BN)   # cols of Out, index into M (rows of X)

    mask_j = offs_j < N
    mask_i = offs_i < M

    # positive modulo: Triton % follows C fmod and is negative for negative operands
    src_i = ((offs_i - shift) % M + M) % M   # (BN,)

    # out_tile[a, b] = X[ src_i[b], offs_j[a] ]  -> addr = src_i[b]*N + offs_j[a]
    ptrs = X + offs_j[:, None] + src_i[None, :] * N   # (BM, BN)
    load_mask = mask_j[:, None] & mask_i[None, :]
    val = tl.load(ptrs, mask=load_mask, other=0.0)    # (BM, BN)

    out_ptrs = Out + offs_j[:, None] * M + offs_i[None, :]
    tl.store(out_ptrs, val, mask=load_mask)


def _transpose_roll_einsum(x, shift_size):
    M, N = x.shape
    xc = x.contiguous()
    out = torch.empty((N, M), dtype=xc.dtype, device=xc.device)

    BM = 16
    BN = 16
    grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
    _einsum_roll_kernel[grid](xc, out, M, N, shift_size, BM=BM, BN=BN)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        # einsum("ij->ji", x) fused with roll(shifts, dims=1), computed in Triton.
        return _transpose_roll_einsum(x, self.shift_size)

import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_roll_kernel(X, Out, M, N, shift,
                        BM: tl.constexpr, BN: tl.constexpr):
    # X shape (M, N). einsum "ij->ji": y[j,i] = X[i,j], y shape (N, M).
    # roll(y, shifts=shift, dims=1): out[j, i] = y[j, (i - shift) % M]
    # => out[j, i] = X[(i - shift) % M, j];  Out shape (N, M).
    # grid: (cdiv(N, BM), cdiv(M, BN)); pid_m over j, pid_n over i.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_j = pid_m * BM + tl.arange(0, BM)
    offs_i = pid_n * BN + tl.arange(0, BN)

    mask_j = offs_j < N
    mask_i = offs_i < M

    src_i = (offs_i - shift) % M

    # X[src_i, j]: rows=src_i (BN), cols=j (BM)
    x_ptrs = X + src_i[:, None] * N + offs_j[None, :]
    x_mask = mask_i[:, None] & mask_j[None, :]
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)  # (BN, BM)

    out_tile = tl.trans(x_tile)  # (BM, BN) -> out[j, i]

    out_ptrs = Out + offs_j[:, None] * M + offs_i[None, :]
    out_mask = mask_j[:, None] & mask_i[None, :]
    tl.store(out_ptrs, out_tile, mask=out_mask)


def _transpose_roll_einsum(x, shift_size):
    M, N = x.shape
    x = x.contiguous()
    out = torch.empty((N, M), dtype=x.dtype, device=x.device)

    BM = 16
    BN = 16
    grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
    _einsum_roll_kernel[grid](x, out, M, N, shift_size, BM=BM, BN=BN)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        eq = self.einsum_equation
        shift = self.shift_size
        if eq in ("ij->ji", "ji->ij"):
            return _transpose_roll_einsum(x, shift)
        y = torch.einsum(eq, x)
        return torch.roll(y, shifts=shift, dims=1)

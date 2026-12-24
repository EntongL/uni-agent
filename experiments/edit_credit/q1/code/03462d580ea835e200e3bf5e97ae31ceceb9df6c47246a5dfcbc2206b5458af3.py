import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_roll_kernel(X, Out, M, N, shift,
                        BM: tl.constexpr, BN: tl.constexpr):
    # X has shape (M, N). einsum "ij->ji" -> y[j,i] = X[i,j], y shape (N, M).
    # roll(y, shifts=shift, dims=1): out[j, i] = y[j, (i - shift) % M]
    # So out[j, i] = X[(i - shift) % M, j]
    # Out shape (N, M). We tile over (j, i).
    pid_m = tl.program_id(0)  # over N (rows of out = j)
    pid_n = tl.program_id(1)  # over M (cols of out = i)

    offs_j = pid_m * BM + tl.arange(0, BM)
    offs_i = pid_n * BN + tl.arange(0, BN)

    # src_i = (i - shift) % M
    src_i = (offs_i - shift) % M

    # gather X[src_i, j] -> tile shape (BM, BN) but we want out[j,i]
    # X is (M, N): X[src_i, j]. Load as (BN, BM) tile: rows=src_i, cols=j
    x_ptrs = X + src_i[:, None] * N + offs_j[None, :]  # (BN, BM)
    x_tile = tl.load(x_ptrs)  # (BN, BM)

    # out[j, i] = x_tile[i, j] -> transpose
    out_tile = tl.trans(x_tile)  # (BM, BN)

    out_ptrs = Out + offs_j[:, None] * M + offs_i[None, :]  # (BM, BN)
    tl.store(out_ptrs, out_tile)


def _transpose_roll_einsum(x, shift_size):
    # x: (M, N) contiguous-ish. Return out (N, M).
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
        # Handle the reference's operator: einsum("ij->ji", x) then roll(shift, dims=1).
        if eq in ("ij->ji", "ji->ij"):
            # "ij->ji": y[j,i] = x[i,j]; "ji->ij": y[i,j] = x[j,i] (same transpose op on 2D)
            # Both produce transpose of x for 2D input. Reference uses ij->ji.
            # out = roll(transpose(x), shift, dims=1)
            return _transpose_roll_einsum(x, shift)
        # Fallback for any other 2D einsum that reduces to transpose: compute via torch
        # then roll, but keep a Triton path for the transpose+roll structure.
        y = torch.einsum(eq, x)
        return torch.roll(y, shifts=shift, dims=1)

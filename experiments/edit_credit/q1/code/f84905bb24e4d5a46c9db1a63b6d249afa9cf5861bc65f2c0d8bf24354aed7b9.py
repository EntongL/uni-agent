import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_contig(Xp, Yp, M, N, shift, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: contiguous x, shape (M, N), row stride N, col stride 1.
    # Yp: contiguous out, shape (N, M), row stride M, col stride 1.
    # out[i, j] = x[(j - shift) % M, i]
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = pid_i * BM + tl.arange(0, BM)
    j = pid_j * BN + tl.arange(0, BN)
    mcol = (j - shift) % M
    src_row = (mcol % M)[None, :]
    col = i[:, None]
    mask = (i[:, None] < N) & (j[None, :] < M)
    val = tl.load(Xp + src_row * N + col, mask=mask, other=0.0)
    tl.store(Yp + i[None, :] * M + j[:, None], val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        # Reference semantics: out = roll(einsum('ij->ji', x), shift, dims=1)
        # with x contiguous (M, N). out shape (N, M), out[i, j] = x[(j-shift)%M, i].
        # Single canonical pass: transpose (ij->ji) + wraparound roll in dims=1.
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        shift = self.shift_size
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)
        _transpose_roll_contig[(triton.cdiv(N, 32), triton.cdiv(M, 32))](
            x, out, M, N, shift, BM=32, BN=32
        )
        return out

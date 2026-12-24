import torch
import triton
import triton.language as tl


# Reference operator:
#   y = torch.einsum("ij->ji", x)   # x [M, N] -> y [N, M],  y[i][j] = x[j][i]
#   y = torch.roll(y, shifts=shift, dims=1)
# roll dim=1 by +shift: out[i][j] = y[i][fmod(j - shift, M)] = x[fmod(j - shift, M)][i]
# out shape [N, M];  out[i][j] = x[fmod(j - shift, M), i]
# x[a][b] is stored at offset a * N + b  (x is [M, N], row-major).
# NOTE: Triton integer % is C-style (truncated, may be negative). torch.roll uses
# Python/floored non-negative modulo, so we force a non-negative result below.


@triton.jit
def _einsum_trans_roll_kernel(
    Xp, Op,
    M, N,
    shift,
    TILE_I: tl.constexpr,
    TILE_J: tl.constexpr,
):
    # pid0 indexes output rows i (0..N-1), pid1 indexes output cols j (0..M-1).
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_off = pid_i * TILE_I + tl.arange(0, TILE_I)  # output row i
    j_off = pid_j * TILE_J + tl.arange(0, TILE_J)  # output col j

    i_mask = i_off < N
    j_mask = j_off < M

    # out[i][j] = x[fmod(j - shift, M), i]
    # floored, non-negative modulo matching torch.roll semantics.
    raw = (j_off - shift) % M
    src_j = (raw + M) % M   # row index into x (depends on j), in [0, M)
    src_i = i_off           # col index into x (depends on i)

    # x offset for element [src_j, src_i] = src_j * N + src_i
    offs = src_j[None, :] * N + src_i[:, None]
    mask = i_mask[:, None] & j_mask[None, :]
    vals = tl.load(Xp + offs, mask=mask, other=0.0)
    tl.store(Op + i_off[:, None] * M + j_off[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        shift = int(self.shift_size)
        M, N = x.shape  # x is [M, N]
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        TILE_I = 32
        TILE_J = 32
        grid = (triton.cdiv(N, TILE_I), triton.cdiv(M, TILE_J))

        _einsum_trans_roll_kernel[grid](
            x, out,
            M, N,
            shift,
            TILE_I=TILE_I,
            TILE_J=TILE_J,
        )
        return out


def get_inputs():
    x = torch.randn(10, 20)
    return [x]


def get_init_inputs():
    einsum_equation = "ij->ji"
    shift_size = 2
    return [einsum_equation, shift_size]

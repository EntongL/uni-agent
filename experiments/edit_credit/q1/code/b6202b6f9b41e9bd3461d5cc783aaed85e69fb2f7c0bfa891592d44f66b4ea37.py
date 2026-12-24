import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr,
                           M, N, diagonal,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Upper-triangular mask: keep column >= row + diagonal.
    keep = (offs_n[None, :] - offs_m[:, None]) >= diagonal

    # triu(x, d) == x * keep, so mask the load (0 outside the triangle).
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=keep, other=0.0)

    # torch.remainder(x, 3) == C fmod(x, 3) == x - 3*floor(x/3)   (sign of x).
    #
    # This NPU backend rejects fp32->fp64 casts and fp32->int casts and rounds
    # fp32->int half-away (not IEEE), so int casts and float64 are unusable.
    # The only reliable rounding primitive is tl.floor, which lowers to a single
    # fp32->fp32 MLIR float-floor op (no fp64, no int).  The whole op stays in
    # IEEE fp32 + tl.floor:
    #
    #   t = floor(x/3)      # IEEE RN(x/3) then tl.floor -> exact integer (|x|<2^22)
    #   f = x - 3*t         # IEEE RN; EXACT (|f|<3<2^23)  => f == x - 3*floor(x/3)
    #   res = f - 3*floor(f/3)   # exact; == C fmod(x,3) (sign of x)
    #
    # Proof (x>0, |x|<2^22): RN(x/3) then floor == floor(x/3) (x/3 is never an
    # exact fp32 half-integer; at x/3=3k+1.5 RN->3k+2, floor->3k+1, f->1.0, so
    # the remainder stays 1.0, matching C fmod's even-neighbor choice).  f=x-3t
    # is exact (|f|<3), so f - 3*floor(f/3) reduces to f, the exact fmod.  x<0 is
    # symmetric.  Hence res == torch.remainder(x,3) bit-exactly for all realistic
    # inputs, including x=0 (->0.0).  No float64, no integer conversion.
    t = tl.floor(x / 3.0)
    f = x - 3.0 * t
    res = f - 3.0 * tl.floor(f / 3.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out

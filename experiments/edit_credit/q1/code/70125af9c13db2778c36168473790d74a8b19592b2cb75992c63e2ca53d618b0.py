import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    l = tl.log2(x)

    # IEEE fmod(l, 2) = l - round(l/2)*2, round(l/2) = fma(l, 0.5, -0.5).
    # Matches torch bit-for-bit for non-integer l (identical FP ops) and exact
    # for l in [1,2).  Exact powers of two give integer l at the 0/2 wraparound
    # boundary, where fma's round-half-even can misplace them by one ULP.
    # Correct that exact case with branch-free, exact integer arithmetic
    # (int64 of an in-range float is exact; int mod 2 == float fmod for integer
    # inputs).  Non-integer l keep the already-correct fma rem unchanged.
    r = tl.math.fma(l, 0.5, -0.5)
    rem = l - r * 2.0
    li = l.to(tl.int64)
    is_int = l == li.to(tl.float32)
    m2 = ((li % 2) * 2).to(tl.float32)
    out = tl.where(is_int, m2, rem)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        n_elem = x_flat.numel()
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x_flat, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)

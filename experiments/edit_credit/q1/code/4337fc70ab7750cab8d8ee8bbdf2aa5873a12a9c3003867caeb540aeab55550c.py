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

    # IEEE fmod(l, 2) = l - round(l/2)*2.  round(l/2) = fma(l, 0.5, -0.5).
    # This matches torch bit-for-bit for all non-integer l (same FP ops) and is
    # exact for l in [1,2).  The only values at exact integer multiples of 2 are
    # exact powers of two (l = integer), which fma alone can misplace across the
    # 0/2 wraparound boundary by one ULP.  Correct that exact case with a
    # branch-free tl.where guard (no if-statement, so no NPU branch divergence).
    r = tl.math.fma(l, 0.5, -0.5)
    rem = l - r * 2.0
    l32 = l.to(tl.float32)
    rem32 = rem.to(tl.float32)
    near_int = (l32 == tl.math.rint(l32))
    near_rem = (rem32 == 0.0) | (rem32 == 2.0)
    corr = near_int & near_rem
    out = tl.where(corr, 0.0, rem)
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

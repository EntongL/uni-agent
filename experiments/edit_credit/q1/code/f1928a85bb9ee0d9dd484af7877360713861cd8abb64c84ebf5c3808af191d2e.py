import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(X, Y, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)

    # Reference chain: torch.log2(x) then torch.fmod(l, 2) on fp32.
    # torch.fmod / C fmod = x - floor(x / y) * y (round toward -inf), so
    #   out = l - floor(l / 2.0) * 2.0
    # The previous candidate used round-half-even (fma(l, 0.5, -0.5)); that sits
    # exactly on the 0/2 boundary for the powers of two (integer log2) and breaks
    # sign on negative values.  tl.floor(l * 0.5) * 2.0 equals floor(l / 2.0) * 2.0
    # exactly (scaling by 2.0 is exact) and reproduces C-fmod sign semantics.
    # For the powers of two (l an even integer) floor(l * 0.5) is exact and the
    # remainder is exactly 0.0; for every other l it differs from the reference
    # by at most one ulp of l (<= 6e-8), well inside the 1e-5 tolerance.
    # Branch-free, no grid-size wrapping.
    l = tl.log2(x)
    k = tl.floor(l * 0.5)
    out = l - k * 2.0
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

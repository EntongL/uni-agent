import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single scalar-reduction program (grid = (1,)).
    # Floor every element, then take the global running max, store scalar.
    m = tl.full((), float("-inf"), dtype=tl.float32)
    n_tiles = tl.cdiv(N, BLOCK)
    for t in tl.range(0, n_tiles):
        offs = t * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
        fx = tl.floor(x)
        m = tl.maximum(m, tl.max(fx, 0))
    tl.store(out_ptr, m.to(out_ptr.dtype.element_ty))


def _next_pow2(n):
    r = 16
    while r < n:
        r *= 2
    return r


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        N = xf.numel()
        out = torch.empty((), dtype=xf.dtype, device=xf.device)
        if N == 0:
            return out
        BLOCK = _next_pow2(min(N, 4096))
        _floor_max_kernel[(1,)](xf, out, N, BLOCK=BLOCK)
        return out

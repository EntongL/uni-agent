import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_cumsum_kernel(x_ptr, out_ptr, divisor, offset, N, BLOCK: tl.constexpr):
    running = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # fmod: v - trunc(v / divisor) * divisor ; cast to int truncates toward zero
        q = (v / divisor).to(tl.int32).to(v.dtype)
        v = v - q * divisor
        acc = tl.cumsum(v) + running
        tl.store(out_ptr + offs, acc + offset, mask=mask)
        running += tl.sum(v)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor, offset):
        super().__init__()
        self.divisor = divisor
        self.offset = offset

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _fmod_cumsum_kernel[(1,)](
            x, out, self.divisor, self.offset, n, BLOCK=64
        )
        return out

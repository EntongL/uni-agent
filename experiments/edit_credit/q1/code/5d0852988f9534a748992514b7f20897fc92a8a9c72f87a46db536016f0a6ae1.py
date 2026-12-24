import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_ge_kernel(X, Out, Dividend, Divisor, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    d = tl.load(Dividend).to(x.dtype)
    q = x / d
    t = tl.maximum(tl.floor(q), tl.minimum(q, tl.floor(q) + 1.0))
    r = x - t * d
    r = tl.where(r == 0, 0.0, r * tl.where(x >= 0, 1.0, -1.0))
    res = (r >= tl.load(Divisor).to(x.dtype)).to(x.dtype)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend, divisor):
        super(ModelNew, self).__init__()
        self.dividend = float(dividend)
        self.divisor = float(divisor)
        self._dv = None
        self._ds = None

    def forward(self, x):
        out = torch.empty_like(x)
        dev = x.device
        if self._dv is None or self._dv.device != dev:
            self._dv = torch.tensor(self.dividend, dtype=torch.float32, device=dev)
            self._ds = torch.tensor(self.divisor, dtype=torch.float32, device=dev)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _fmod_ge_kernel[grid](x, out, self._dv, self._ds, n, BLOCK=block)
        return out

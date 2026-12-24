import torch
import triton
import triton.language as tl


# Fused remainder + whole-tensor equality in ONE program. A single 1D
# contiguous program walks the whole (M, N) tensor in flat tiles: computes
# torch.remainder(D, V) into X, and simultaneously reduces a mismatch bit
# against R. One kernel launch total.
@triton.jit
def _fused_kernel(D, V, R, X, FLAG, total, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    ne = tl.zeros((BLOCK_SIZE,), dtype=tl.int8)
    for off in range(0, total, BLOCK_SIZE):
        idx = off + base
        d = tl.load(D + idx)
        v = tl.load(V + idx)
        q = tl.floor(d / v)
        r = d - q * v
        tl.store(X + idx, r)
        b = tl.load(R + idx)
        ne = tl.where(r != b, 1, ne)
    any_ne = tl.max(ne, axis=0)
    tl.store(FLAG, any_ne)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))
        self._total = int(torch.tensor(dividend_shape).prod().item())
        self._BS = 256
        self._shape = tuple(dividend_shape)
        self._flag = torch.zeros((1,), dtype=torch.int8)

    def forward(self, x):
        dev = self.dividend.device
        dt = self.dividend.dtype
        x_out = torch.empty((self._total,), dtype=dt, device=dev)
        flag = self._flag.npu(device=dev)
        _fused_kernel[(1,)](self.dividend, self.divisor, self.result,
                            x_out, flag, self._total, self._BS)
        return x_out.view(self._shape), flag

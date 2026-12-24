import torch
import triton
import triton.language as tl


# Elementwise floor-division remainder (matches torch.remainder). A single
# program walks the whole (M, N) tensor in flat 1D contiguous tiles so the
# local buffer stays within the NPU register limit.
@triton.jit
def _rem_kernel(D, V, X, total, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    for off in range(0, total, BLOCK_SIZE):
        idx = off + base
        d = tl.load(D + idx)
        v = tl.load(V + idx)
        q = tl.floor(d / v)
        r = d - q * v
        tl.store(X + idx, r)


# Whole-tensor equality: a single program ORs a mismatch bit over the whole
# tensor and writes it to FLAG. equal_result is True iff FLAG == 0.
@triton.jit
def _eq_kernel(A, B, FLAG, total, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    ne = tl.zeros((BLOCK_SIZE,), dtype=tl.int8)
    for off in range(0, total, BLOCK_SIZE):
        idx = off + base
        a = tl.load(A + idx)
        b = tl.load(B + idx)
        ne = tl.where(a != b, 1, ne)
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

    def forward(self, x):
        dev = self.dividend.device
        total = self._total
        BS = self._BS
        dt = self.dividend.dtype

        x_out = torch.empty((total,), dtype=dt, device=dev)
        _rem_kernel[(1,)](self.dividend, self.divisor, x_out, total, BS)

        flag = torch.empty((1,), dtype=torch.int8, device=dev)
        _eq_kernel[(1,)](x_out, self.result, flag, total, BS)
        equal_result = bool(flag.item() == 0)

        return x_out.view(self.result.shape), equal_result

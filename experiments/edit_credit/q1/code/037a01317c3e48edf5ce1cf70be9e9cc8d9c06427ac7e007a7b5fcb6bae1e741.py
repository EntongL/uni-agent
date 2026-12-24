import torch
import triton
import triton.language as tl


# Elementwise floor-division remainder (matches torch.remainder) for the
# special-case element shape (128, 256). One program handles the whole tensor.
@triton.jit
def _rem_kernel(D, V, X, M: tl.constexpr, N: tl.constexpr):
    rm = tl.arange(0, M)
    cn = tl.arange(0, N)
    offs = rm[:, None] * N + cn[None, :]
    d = tl.load(D + offs)
    v = tl.load(V + offs)
    q = tl.floor(d / v)
    r = d - q * v
    tl.store(X + offs, r)


# Whole-tensor equality: one program loads both (M, N) tensors and reduces a
# mismatch count into FLAG. equal_result is True iff FLAG == 0.
@triton.jit
def _eq_kernel(A, B, FLAG, M: tl.constexpr, N: tl.constexpr):
    rm = tl.arange(0, M)
    cn = tl.arange(0, N)
    offs = rm[:, None] * N + cn[None, :]
    a = tl.load(A + offs)
    b = tl.load(B + offs)
    ne = tl.sum((a != b).to(tl.int8), axis=None)
    tl.store(FLAG, ne)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))
        self._M = dividend_shape[0]
        self._N = dividend_shape[1]

    def forward(self, x):
        dev = self.dividend.device
        M = self._M
        N = self._N
        shape = (M, N)
        dt = self.dividend.dtype

        x_out = torch.empty(shape, dtype=dt, device=dev)
        _rem_kernel[(1,)](self.dividend, self.divisor, x_out, M, N)

        flag = torch.empty((1,), dtype=torch.int8, device=dev)
        _eq_kernel[(1,)](x_out, self.result, flag, M, N)
        equal_result = bool(flag.item() == 0)

        return x_out, equal_result

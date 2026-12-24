import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# expm1 via Horner evaluation of the classical 9-term polynomial approximation
# (Kahan / Numerical Recipes).  Only +,-,* and tl.exp are used, which are
# portable elementwise math ops across the KernelGYM triton toolkits.
#   expm1(x) ~= x*(c0 + x*(c1 + x*(c2 + ... + x*c8)))
# ----------------------------------------------------------------------------
_C0 = 1.0
_C1 = 0.5
_C2 = 0.041666666666666664   # 1/6!
_C3 = 0.0024999999999999999  # 1/7!
_C4 = 0.00013888888888888890  # 1/8!
_C5 = 0.000006944444444444445  # 1/9!
_C6 = 0.00000030303030303030304  # 1/10!
_C7 = 0.000000011904761904761905  # 1/11!
_C8 = 0.0000000004166666666666667  # 1/12!


@triton.jit
def _expm1_poly(x):
    p = _C8
    p = p * x + _C7
    p = p * x + _C6
    p = p * x + _C5
    p = p * x + _C4
    p = p * x + _C3
    p = p * x + _C2
    p = p * x + _C1
    p = p * x + _C0
    return x * p


@triton.jit
def _expm1(x):
    # Kahan expm1: poly for small |x|, exp(x)-1 for large |x| (fp32 accum).
    xf = x.to(tl.float32)
    small = tl.abs(xf) < 0.6931471805599453
    poly = _expm1_poly(xf)
    big = tl.exp(xf) - 1.0
    v = tl.where(small, poly, big)
    return v.to(x.dtype)


@triton.jit
def _stack_expm1_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    # x: (N, K) row-major.  y: (K, N) row-major  (== stack([expm1(xi) for xi in x])).
    #   y[k, n] = expm1(x[n, k])
    # One program per output row k (coalesced contiguous write); strided read x[:, k].
    k = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    nmask = offs_n < N
    xv = tl.load(x_ptr + offs_n * BLOCK_SIZE + k, mask=nmask, other=0.0)
    ev = _expm1(xv)
    tl.store(y_ptr + k * N + offs_n, ev, mask=nmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        K = x.shape[1]
        y = torch.empty((K, N), device=x.device, dtype=x.dtype)
        BS = triton.next_power_of_2(N)
        _stack_expm1_kernel[(K,)](x, y, N, BLOCK_SIZE=BS)
        return y


def get_inputs():
    x = torch.randn(5, 3)
    return [x]


def get_init_inputs():
    return [get_inputs()[0].shape[1]]

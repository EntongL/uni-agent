import torch
import triton
import triton.language as tl


@triton.jit
def _pow_torch(base, exponent):
    # Mirror torch.pow / libm pow scalar-exponent semantics elementwise.
    # For base >= 0: exp(exponent * log(base)).
    # For base < 0 with integer-valued exponent: sign handling.
    # For base < 0 with non-integer exponent: NaN (matches torch).
    abs_base = tl.abs(base)
    is_neg = base < 0
    # integer-valued exponent check
    exp_floor = tl.floor(exponent)
    is_int_exp = (exp_floor == exponent)
    # magnitude via exp/exp(log)
    mag = tl.exp(exponent * tl.log(abs_base + (abs_base == 0).to(tl.float32) * 0.0))
    # handle base == 0: 0**positive = 0 ; keep simple, cos rarely exactly 0
    zero_base = (base == 0)
    # sign for negative base and integer exponent
    # (-1)^n : n even -> +1, n odd -> -1
    n_int = exp_floor.to(tl.int32)
    neg_odd = is_neg & is_int_exp & ((n_int % 2) != 0)
    sign = tl.where(neg_odd, -1.0, 1.0)
    # NaN when negative base and non-integer exponent
    nan_case = is_neg & (~is_int_exp)
    res = sign * mag
    res = tl.where(zero_base & (exponent > 0), 0.0, res)
    res = tl.where(nan_case, float('nan'), res)
    return res


@triton.jit
def _cos_pow_kernel(X, Y, n_elements, power, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    c = tl.cos(x)
    out = _pow_torch(c, power)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = float(power)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x, y, n_elements, self.power, BLOCK_SIZE=BLOCK_SIZE)
        return y

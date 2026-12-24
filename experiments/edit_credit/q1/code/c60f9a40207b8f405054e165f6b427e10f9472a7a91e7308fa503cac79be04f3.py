import torch
import triton
import triton.language as tl


@triton.jit
def _cos_pow_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr, power):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    c = tl.cos(x)
    # match torch.pow(c, power) for a python float power.
    # positive base: exp(power * log(c))
    # integer power: signed magnitude; even -> +, odd -> sign(c)
    # non-integer power with negative base: NaN (torch semantics)
    ac = tl.abs(c)
    ac_safe = tl.maximum(ac, 1e-38)
    mag = tl.exp(power * tl.log(ac_safe))
    mag = tl.where(ac == 0, tl.where(power > 0, 0.0, float('inf')), mag)
    p_floor = tl.floor(power)
    is_int_pow = (power - p_floor) == 0
    p_int = p_floor.to(tl.int32)
    even_int = is_int_pow & ((p_int % 2) == 0)
    neg = c < 0
    res_pos = mag
    res_odd = tl.where(neg, -mag, mag)
    res_nan = float('nan')
    res = tl.where(is_int_pow, tl.where(even_int, res_pos, res_odd), tl.where(neg, res_nan, res_pos))
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, power: float):
        super().__init__()
        self.power = power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        x_1d = x.reshape(-1)
        out_1d = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_pow_kernel[grid](x_1d, out_1d, n_elements, BLOCK_SIZE=BLOCK_SIZE, power=self.power)
        return out

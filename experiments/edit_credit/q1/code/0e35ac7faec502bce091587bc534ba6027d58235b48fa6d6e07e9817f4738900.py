import torch
import triton
import triton.language as tl


@triton.jit
def _acos_log2_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    one = tl.full((), 1.0, dtype=x.dtype)

    # --- asin(x) via Newton refinement, using only sqrt/exp/log2 ---
    # initial guess: Taylor series of asin (accurate near 0)
    x2 = x * x
    p = 0.0001984126984126984
    p = p * x2 + 0.008333333333333333
    p = p * x2 + 0.16666666666666666
    p = p * x2 + 1.0
    a = x * p

    # Newton: a_{n+1} = a_n + (a_n - sin(a_n)) / cos(a_n)
    # sin/cos built from exp/log2 (no tl.sin / tl.cos available)
    for _ in tl.static_range(3):
        e = tl.exp(a * 1.0)
        c = (e + 1.0 / e) * 0.5
        s = (e - 1.0 / e) * 0.5
        a = a + (a - s) / c

    # acos(x) = pi/2 - asin(x)
    ac = 1.5707963267948966 - a
    y = tl.log2(ac)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

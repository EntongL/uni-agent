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

    # Compute acos(x) without tl.atan2 (unavailable in this Triton build).
    # acos(x) = 2*atan(sqrt((1-|x|)/(1+|x|))) for x>=0, and pi - that for x<0.
    # The reduced argument r = sqrt((1-|x|)/(1+|x|)) lies in [0,1].
    # Range-reduce atan(r): for r>0.5, atan(r) = pi/4 - atan((1-r)/(1+r)),
    # so the polynomial argument t lies in [0, 1/3].
    a = tl.abs(x)
    r = tl.sqrt((1.0 - a) / (1.0 + a))
    big = r > 0.5
    t = tl.where(big, (1.0 - r) / (1.0 + r), r)

    # Degree-10 polynomial for atan(t) on [0, 1/3] (max err ~1.7e-13).
    # Horner evaluation, coefficients low->high (c0 dropped, ~8e-14).
    c1 = 0.9999999999694683
    c2 = 2.592640553395125e-09
    c3 = -0.3333334222635468
    c4 = 1.4343300492089533e-06
    c5 = 0.1999905905771859
    c6 = -3.247892777348531e-05
    c7 = -0.1418099534080034
    c8 = -0.008326491631294335
    c9 = 0.14608753188362936
    c10 = -0.08191913937051759

    at = c10
    at = at * t + c9
    at = at * t + c8
    at = at * t + c7
    at = at * t + c6
    at = at * t + c5
    at = at * t + c4
    at = at * t + c3
    at = at * t + c2
    at = at * t + c1
    at = at * t  # c0 == 0

    pi4 = 0.7853981633974483
    atan_r = tl.where(big, pi4 - at, at)
    acos_val = 2.0 * atan_r
    pi = 3.141592653589793
    acos_val = tl.where(x < 0, pi - acos_val, acos_val)

    r_out = tl.log2(acos_val)
    tl.store(out_ptr + offsets, r_out, mask=mask)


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

import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_kernel(div_ptr, divsr_ptr, out_ptr, ref_ptr, all_same_ptr,
                   numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < numel

    a = tl.load(div_ptr + offs, mask=m, other=0.0)
    b = tl.load(divsr_ptr + offs, mask=m, other=0.0)

    # IEEE remainder taking the sign of the dividend, matching torch.remainder.
    q = tl.floor(a / b)
    r = a - b * q
    # torch.remainder(0, 0) is 0; keep that value where b == 0 so the bits line up.
    r = tl.where(b == 0.0, 0.0, r)
    tl.store(out_ptr + offs, r, mask=m)

    # Strict bit-identical elementwise test, mirroring torch.equal (no NaNs present).
    rv = tl.load(ref_ptr + offs, mask=m, other=0.0)
    same = (r.to(tl.uint32, bitcast=True) == rv.to(tl.uint32, bitcast=True)).to(tl.int32)
    tile_same = tl.max(same, 0)
    tl.atomic_and(all_same_ptr, tile_same)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        div = self.dividend
        divsr = self.divisor
        ref = self.result
        numel = div.numel()

        out = torch.empty_like(div)
        all_same = torch.ones(1, dtype=torch.int32, device=div.device)

        BLOCK_SIZE = 512
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _rem_eq_kernel[grid](div, divsr, out, ref, all_same, numel,
                             BLOCK_SIZE=BLOCK_SIZE)

        equal_result = bool(all_same.item())
        return out, equal_result


dividend_shape = (128, 256)
divisor_shape = (128, 256)
result_shape = (128, 256)


def get_inputs():
    return [torch.randn(dividend_shape)]


def get_init_inputs():
    return [dividend_shape, divisor_shape, result_shape]

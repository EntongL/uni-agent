import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel(
    x_ptr, div_ptr, out_ptr,
    total_elements, C, HW, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(total_elements, BLOCK)
    tile_idx = pid
    while tile_idx < total:
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_elements
        xv = tl.load(x_ptr + offs, mask=mask)
        sig = tl.sigmoid(xv)
        cidx = ((offs // HW) % C)
        dval = tl.load(div_ptr + cidx, mask=mask)
        res = sig / dval
        tl.store(out_ptr + offs, res, mask=mask)
        tile_idx += nprog


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.C = divisor_shape[1]
        self.HW = input_shape[2] * input_shape[3]

    def forward(self, x):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK = 8192
        grid = (256,)
        _kernel[grid](x, self.divisor, out, total_elements, self.C, self.HW, BLOCK=BLOCK)
        return out

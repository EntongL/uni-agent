import torch
import triton
import triton.language as tl


@triton.jit
def _fused_acos_base2_kernel(inp, res, total, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = idx < total
    v = tl.load(inp + idx, mask=valid, other=0.0)
    sq = v * v
    # asin(v) via Taylor: v * (1 + sum a_k (v^2)^k)
    a1 = 0.5
    a2 = 0.041666666666666664
    a3 = 0.0026041666666666665
    a4 = 0.00018626760563380284
    a5 = 0.000015893818840188767
    a6 = 0.0000014851332563918963
    a7 = 0.00000015142083333333333
    a8 = 0.000000016300000000000000
    a9 = 0.0000000018125000000000000
    a10 = 0.00000000020600000000000000
    poly = a10
    poly = poly * sq + a9
    poly = poly * sq + a8
    poly = poly * sq + a7
    poly = poly * sq + a6
    poly = poly * sq + a5
    poly = poly * sq + a4
    poly = poly * sq + a3
    poly = poly * sq + a2
    poly = poly * sq + a1
    asin_v = v * (1.0 + poly)
    acos_v = 1.57079632679489661923 - asin_v
    # log2(acos_v) = ln(acos_v) / ln(2)
    out = tl.log(acos_v) * 1.4426950408889634
    tl.store(res + idx, out, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(x)
        numel = x.numel()
        TILE = 128
        grid = (triton.cdiv(numel, TILE),)
        _fused_acos_base2_kernel[grid](x, result, numel, TILE=TILE)
        return result

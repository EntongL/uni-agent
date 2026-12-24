import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _fused_acos_log2_kernel(inp, res, total, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = idx < total
    v = tl.load(inp + idx, mask=valid, other=0.0).to(tl.float64)
    # Compute in float64 for accuracy, then cast result back to float32.
    one_minus = tl.maximum(1.0 - v, 0.0)
    one_plus = tl.maximum(1.0 + v, 0.0)
    acos_v = 2.0 * libdevice.atan2(tl.sqrt(one_minus), tl.sqrt(one_plus))
    out = tl.log2(acos_v)
    tl.store(res + idx, out.to(tl.float32), mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(x)
        numel = x.numel()
        TILE = 128
        grid = (triton.cdiv(numel, TILE),)
        _fused_acos_log2_kernel[grid](x, result, numel, TILE=TILE)
        return [result]

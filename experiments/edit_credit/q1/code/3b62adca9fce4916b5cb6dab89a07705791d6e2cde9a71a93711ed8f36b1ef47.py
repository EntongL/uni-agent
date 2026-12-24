import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, n, decimals, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    scale = tl.exp2(tl.log2(10.0) * decimals)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xr = libdevice.rint(x * scale) / scale
        isinf = (libdevice.isinf(xr) != 0)
        tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, n, self.round_decimals, BLOCK=BLOCK)
        return out

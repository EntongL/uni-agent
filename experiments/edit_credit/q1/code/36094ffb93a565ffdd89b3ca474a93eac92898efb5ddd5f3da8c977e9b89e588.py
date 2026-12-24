import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, n, decimals, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    scale = 1.0
    i = 0
    while i < decimals:
        scale = scale * 10.0
        i = i + 1
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        x = tl.math.floor(x * scale + 0.5) / scale
        out = (x == x) & (x * 0.0 != 0.0)
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.bool)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, n, self.round_decimals, BLOCK=BLOCK)
        return out

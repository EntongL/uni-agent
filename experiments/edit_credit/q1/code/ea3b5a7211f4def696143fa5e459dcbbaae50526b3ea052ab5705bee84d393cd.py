import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rsqrt_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n, num * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.floor(x)
        y = tl.rsqrt(y)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (256,)
        _floor_rsqrt_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

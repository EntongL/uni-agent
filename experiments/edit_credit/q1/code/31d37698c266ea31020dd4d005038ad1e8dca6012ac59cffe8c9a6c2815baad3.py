import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_square_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        r = tl.rsqrt(x)
        y = r * r
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _rsqrt_square_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

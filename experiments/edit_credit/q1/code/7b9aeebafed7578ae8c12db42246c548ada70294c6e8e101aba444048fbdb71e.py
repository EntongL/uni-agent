import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_square_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        r = tl.rsqrt(x)
        y = r * r
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (min(256, triton.cdiv(n, BLOCK)),)
        _rsqrt_square_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

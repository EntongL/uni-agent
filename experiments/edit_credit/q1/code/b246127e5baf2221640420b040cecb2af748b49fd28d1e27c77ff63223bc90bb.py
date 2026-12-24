import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_square_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        r = tl.math.rsqrt(x)
        y = r * r
        tl.store(Out + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _rsqrt_square_kernel[grid](x, out, n, BLOCK=1024)
        return out

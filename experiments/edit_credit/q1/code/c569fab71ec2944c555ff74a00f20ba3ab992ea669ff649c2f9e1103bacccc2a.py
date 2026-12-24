import torch
import triton
import triton.language as tl


@triton.jit
def _floor_rsqrt_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        x = tl.floor(x)
        y = tl.rsqrt(x)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (256,)
        _floor_rsqrt_kernel[grid](x, out, n, BLOCK=block)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(X, Out, N, BLOCK: tl.constexpr):
    nprog = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    step = nprog * BLOCK
    while start < N:
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        xb = x.to(tl.int32, bitcast=True)
        biased = (xb + (0x7FFFFF << 23)) & 0x7FFFFF
        r = (biased.to(tl.int64) * 0x0008000000000000).to(tl.float32, bitcast=True)
        y = tl.where(r < 0, 0.0, r)
        tl.store(Out + offs, y, mask=mask)
        start += step


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        _round_clamp_kernel[(256,)](x, out, n, BLOCK=block)
        return out

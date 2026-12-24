import torch
import triton
import triton.language as tl


@triton.jit
def _round_clamp_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = numel
    for off in range(pid * BLOCK, total, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + idx, mask=mask)
        r = tl.where(v >= 0, v + 0.5, v - 0.5).to(tl.int32).to(tl.float32)
        v = tl.where(r < 0, 0.0, r)
        tl.store(out_ptr + idx, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 4096
        grid = (256,)
        _round_clamp_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

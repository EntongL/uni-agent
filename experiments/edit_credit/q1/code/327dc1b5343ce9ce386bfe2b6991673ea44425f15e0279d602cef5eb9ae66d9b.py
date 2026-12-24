import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.cdiv(numel, BLOCK)
    for i in range(pid, total, nprog):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        v = tl.load(x_ptr + off, mask=mask)
        r = tl.abs(v) == tl.cast(float('inf'), v.dtype)
        tl.store(out_ptr + off, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.empty((numel,), dtype=torch.bool, device=x.device)
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

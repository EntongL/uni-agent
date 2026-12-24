import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(numel, BLOCK)
    for i in range(pid, total, num_progs):
        off = i * BLOCK + tl.arange(0, BLOCK)
        mask = off < numel
        vals = tl.load(x_ptr + off, mask=mask)
        result = tl.abs(vals) == float('inf')
        tl.store(out_ptr + off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.empty((numel,), dtype=torch.bool, device=x.device)
        grid = (256,)
        BLOCK = 4096
        _flatten_isinf_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

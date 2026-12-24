import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total_progs = tl.num_programs(0)
    for i in range(pid * BLOCK, numel, total_progs * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < numel
        vals = tl.load(x_ptr + offs, mask=mask)
        result = (vals == float('inf')) | (vals == float('-inf'))
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = torch.flatten(x).shape
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        numel = out.numel()
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

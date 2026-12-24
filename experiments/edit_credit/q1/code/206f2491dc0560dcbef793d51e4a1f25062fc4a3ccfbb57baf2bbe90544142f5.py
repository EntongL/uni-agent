import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.program_id(0) * 0 + tl.arange(0, BLOCK)
        # recompute base offset for this tile
        base = off
        mask = base + tl.arange(0, BLOCK) < n_elements
        vals = tl.load(x_ptr + base + tl.arange(0, BLOCK), mask=mask)
        result = tl.math.isinf(vals)
        tl.store(out_ptr + base + tl.arange(0, BLOCK), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[1:], dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

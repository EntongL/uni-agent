import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        base = off
        mask = base + tl.arange(0, BLOCK) < n_elements
        vals = tl.load(x_ptr + base + tl.arange(0, BLOCK), mask=mask)
        # isinf: value equals +inf or -inf
        result = (vals == float('inf')) | (vals == float('-inf'))
        tl.store(out_ptr + base + tl.arange(0, BLOCK), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_elements = x.numel()
        out = torch.empty((n_elements,), dtype=torch.bool, device=x.device)
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

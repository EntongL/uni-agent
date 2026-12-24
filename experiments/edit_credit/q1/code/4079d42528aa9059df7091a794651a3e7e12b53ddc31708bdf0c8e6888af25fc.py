import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        vals = tl.load(x_ptr + idx, mask=mask)
        result = tl.abs(vals) == float('inf')
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[1:], dtype=torch.bool, device=x.device)
        n_elements = out.numel()
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, n_elements, BLOCK=4096)
        return out

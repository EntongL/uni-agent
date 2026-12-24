import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        vals = tl.load(x_ptr + idx, mask=mask)
        result = tl.math.isinf(vals)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], -1, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

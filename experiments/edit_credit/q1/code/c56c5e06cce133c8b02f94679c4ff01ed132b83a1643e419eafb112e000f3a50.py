import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_add_kernel(x_ptr, t_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        t = tl.load(t_ptr + offs, mask=mask)
        x = tl.minimum(tl.maximum(x, 0.0), 1.0)
        out = x + t
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clamp_add_kernel[grid](x, t, out, n_elements, BLOCK=BLOCK)
        return out

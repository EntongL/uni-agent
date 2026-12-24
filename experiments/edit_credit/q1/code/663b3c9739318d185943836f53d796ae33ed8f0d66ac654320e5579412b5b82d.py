import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    local = tl.zeros((BLOCK,), dtype=tl.float32)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gelu = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        local += gelu
    partial = tl.sum(local, axis=0)
    tl.atomic_add(out_ptr, partial)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK = 1024
        grid = (256,)
        _gelu_sum_kernel[grid](x_flat, out, n_elements, BLOCK=BLOCK)
        return out

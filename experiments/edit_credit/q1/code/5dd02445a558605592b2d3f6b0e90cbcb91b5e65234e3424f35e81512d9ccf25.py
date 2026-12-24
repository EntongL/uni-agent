import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    local = tl.sum(gelu)
    tl.store(out_ptr + pid, local)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        BLOCK = 1024
        nprog = triton.cdiv(numel, BLOCK)
        partials = torch.empty(nprog, device=x.device, dtype=x.dtype)
        _gelu_sum_kernel[(nprog,)](x, partials, numel, BLOCK=BLOCK, num_warps=4)
        return torch.sum(partials)

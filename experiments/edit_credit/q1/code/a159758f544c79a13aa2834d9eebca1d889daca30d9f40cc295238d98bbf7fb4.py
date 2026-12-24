import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_sigmoid_kernel(X, Y, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        silu = x * tl.sigmoid(x)
        out = tl.sigmoid(silu)
        tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _silu_sigmoid_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

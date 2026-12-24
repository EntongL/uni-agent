import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    numel = tl.num_programs(0)
    # loop tiles across the flattened tensor
    for base in range(pid * BLOCK, N, numel * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask)
        result = tl.abs(vals) == float('inf')
        tl.store(Out + offs, result.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], x.numel() // x.shape[0], dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

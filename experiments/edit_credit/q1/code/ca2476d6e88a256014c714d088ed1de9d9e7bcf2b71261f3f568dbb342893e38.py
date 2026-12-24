import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(X, OUT, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    total = tl.cdiv(numel, BLOCK)
    for i in range(pid, total, num_prog):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(X + offs, mask=mask)
        tl.store(OUT + offs, tl.abs(x) == float("inf"), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 4096
        grid = (256,)
        _flatten_isinf_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_partial_sum_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        gelu = x * 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
        acc += tl.where(mask, gelu, 0.0)
    partial = tl.sum(acc, axis=0)
    tl.atomic_add(Out, partial)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _gelu_partial_sum_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

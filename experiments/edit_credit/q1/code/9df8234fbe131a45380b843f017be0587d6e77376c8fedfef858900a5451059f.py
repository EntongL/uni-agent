import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu_threshold_kernel(x_ptr, threshold_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    threshold = tl.load(threshold_ptr)
    for i in range(pid, n_elements, num_progs * BLOCK):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        elu = tl.where(x > 0, x, tl.exp(x) - 1)
        result = tl.where(x > threshold, elu, 0.0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _elu_threshold_kernel[grid](
            x, threshold, out, n_elements, BLOCK=BLOCK,
            num_warps=8,
        )
        return out

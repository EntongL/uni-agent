import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_relu6_kernel(x_ptr, out_ptr, n_elements, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    numel = tl.cdiv(n_elements, BLOCK)
    for off in range(pid, numel, tl.num_programs(0)):
        idx = off * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = x / divisor
        y = tl.minimum(tl.maximum(y, 0.0), 6.0)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, inplace=False):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _div_relu6_kernel[grid](x, out, n_elements, self.divisor, BLOCK=BLOCK)
        return out

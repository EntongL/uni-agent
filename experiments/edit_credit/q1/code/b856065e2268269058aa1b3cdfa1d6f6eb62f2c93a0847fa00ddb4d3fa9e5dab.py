import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_mul_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(0, n_elements, BLOCK * num_progs):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = x * 1.5
        # hardswish: x * relu6(x + 3) / 6
        y = y * tl.maximum(tl.minimum(y + 3.0, 6.0), 0.0) / 6.0
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _hardswish_mul_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

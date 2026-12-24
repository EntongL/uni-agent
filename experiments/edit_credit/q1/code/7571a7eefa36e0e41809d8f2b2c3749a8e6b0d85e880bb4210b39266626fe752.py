import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_abs_kernel(x_ptr, out_ptr, n_elements, min_val, max_val,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        x = tl.minimum(tl.maximum(x, min_val), max_val)
        x = tl.where(x < 0, x * -1, x)
        tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _clip_abs_kernel[grid](
            x, out, n_elements, self.min_val, self.max_val,
            BLOCK=BLOCK,
        )
        return out

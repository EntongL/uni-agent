import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_where_kernel(x_ptr, out_ptr, n, min_val, max_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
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
        out = torch.empty_like(x)
        n = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK = 1024
        grid = (256,)
        _clip_where_kernel[grid](
            x_flat, out_flat, n, self.min_val, self.max_val,
            BLOCK=BLOCK, num_warps=4,
        )
        return out

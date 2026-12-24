import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_where_kernel(x_ptr, out_ptr, n, min_val, max_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.minimum(tl.maximum(x, min_val), max_val)
        x = tl.where(x < 0, x * -1, x)
        tl.store(out_ptr + idx, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK = 1024
        grid = (256,)
        _clip_where_kernel[grid](
            x_flat,
            out_flat,
            n,
            self.min_val,
            self.max_val,
            BLOCK=BLOCK,
        )
        return out

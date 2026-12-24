import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_log_kernel(x_ptr, out_ptr, n, log_min, log_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.maximum(tl.minimum(x, log_max), log_min)
        y = tl.log(x)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, log_min, log_max):
        super().__init__()
        self.log_min = log_min
        self.log_max = log_max

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK = 256
        grid = (256,)
        _clip_log_kernel[grid](
            x_flat, out_flat, n, self.log_min, self.log_max,
            BLOCK=BLOCK,
        )
        return out

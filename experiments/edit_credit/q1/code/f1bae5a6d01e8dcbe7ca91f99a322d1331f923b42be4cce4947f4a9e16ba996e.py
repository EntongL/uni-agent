import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_log_kernel(x_ptr, out_ptr, n, log_min, log_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, n, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.minimum(tl.maximum(x, log_min), log_max)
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
        BLOCK = 1024
        _clip_log_kernel[(256,)](
            x, out, n, self.log_min, self.log_max, BLOCK=BLOCK
        )
        return out

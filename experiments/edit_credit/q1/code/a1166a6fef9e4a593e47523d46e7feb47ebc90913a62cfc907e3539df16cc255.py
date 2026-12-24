import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(x_ptr, out_ptr, num_pos, group_size, BLOCK: tl.constexpr):
    # Each position holds a contiguous group of `group_size` channels along the
    # reduction dim.  Compute LogSoftmax over that group, then abs.
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for pos in range(pid, num_pos, num_progs):
        offs = tl.arange(0, BLOCK)
        mask = offs < group_size
        x = tl.load(x_ptr + pos * group_size + offs, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        log_s = tl.log(tl.sum(e, axis=0))
        logp = x - x_max - log_s
        tl.store(out_ptr + pos * group_size + offs, tl.abs(logp), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        group_size = x.shape[1] * x.shape[2]
        num_pos = x.numel() // group_size
        BLOCK = triton.next_power_of_2(group_size)
        _logsoftmax_abs_kernel[(256,)](
            x,
            out,
            num_pos,
            group_size,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

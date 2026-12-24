import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, acc_ptr, done_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for start in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += tl.sum(diff * diff)
    tl.atomic_add(acc_ptr, total)
    done = tl.atomic_add(done_ptr, 1)
    if done == num_progs - 1:
        tl.store(out_ptr, tl.load(acc_ptr) / numel)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        dev = x.device
        buf = torch.zeros(2, device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _relu_mse_kernel[(256,)](x, y, buf[0], buf[1], out, numel, BLOCK=1024)
        return out

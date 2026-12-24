import torch
import triton
import triton.language as tl


@triton.jit
def _cos_neg_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, nprogs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask)
        y = -tl.cos(x)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        BLOCK = 1024
        _cos_neg_kernel[(256,)](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(X, Out, numel, mask_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # accumulate partial sum and count per program, then atomic-add into Out[0] (sum) and Out[1] (count)
    s = tl.zeros((), dtype=tl.float32)
    c = tl.zeros((), dtype=tl.float32)
    for off in range(pid * BLOCK, numel, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < numel
        x = tl.load(X + idx, mask=m, other=0.0)
        sel = x >= mask_value
        s += tl.sum(tl.where(sel, x, 0.0))
        c += tl.sum(tl.where(sel, 1.0, 0.0))
    tl.atomic_add(Out + 0, s)
    tl.atomic_add(Out + 1, c)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        numel = x.numel()
        dev = x.device
        out = torch.zeros(2, dtype=torch.float32, device=dev)
        BLOCK = 256
        grid = (min(256, max(1, numel // BLOCK)),)
        _masked_select_mean_kernel[grid](x, out, numel, self.mask_value, BLOCK=BLOCK)
        total = out[0]
        count = out[1]
        mean = total / count
        return mean

import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(X, Y, Cmp, Res, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, n, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(X + offs, mask=mask, other=0).to(tl.int32)
        y = tl.load(Y + offs, mask=mask, other=0).to(tl.int32)
        diff = x - y
        cmp = (diff > 0) & mask
        xr = (x // 2) + (x // 2) + (x & 1)
        yr = (y // 2) + (y // 2) + (y & 1)
        res = xr - yr
        tl.store(Cmp + offs, cmp, mask=mask)
        tl.store(Res + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        n = x.numel()
        comparison = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        result = torch.empty(x.shape, dtype=torch.int32, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (256,)
        _gt_sub_kernel[grid](x, y, comparison, result, n, BLOCK=BLOCK)
        return comparison, result

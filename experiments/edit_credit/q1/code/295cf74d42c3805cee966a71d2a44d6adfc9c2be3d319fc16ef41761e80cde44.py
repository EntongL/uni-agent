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
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        tl.store(Cmp + offs, x > y, mask=mask)
        tl.store(Res + offs, x - y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        comparison = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (256,)
        _gt_sub_kernel[grid](x, y, comparison, result, n, BLOCK=BLOCK)
        return comparison, result

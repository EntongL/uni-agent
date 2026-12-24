import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(X, Y, Cmp, Res, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(Cmp + offs, x > y)
    tl.store(Res + offs, x - y)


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
        grid = (1,)
        _gt_sub_kernel[grid](x, y, comparison, result, BLOCK=BLOCK)
        return comparison, result

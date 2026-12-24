import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(x_ptr, y_ptr, cmp_ptr, sub_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    cmp = tl.math.gt(x, y)
    sub = x - y
    tl.store(cmp_ptr + offs, cmp, mask=mask)
    tl.store(sub_ptr + offs, sub, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        n = x.numel()
        comparison = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (1,)
        _gt_sub_kernel[grid](x, y, comparison, result, n, BLOCK=BLOCK)
        return comparison, result

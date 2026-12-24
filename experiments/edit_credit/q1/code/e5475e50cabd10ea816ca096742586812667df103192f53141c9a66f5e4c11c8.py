import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(x_ptr, y_ptr, cmp_ptr, res_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    cmp = tl.where(x > y, 1, 0)
    res = x - y
    tl.store(cmp_ptr + offs, cmp.to(cmp_ptr.dtype.element_ty), mask=mask)
    tl.store(res_ptr + offs, res.to(res_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        n = x.numel()
        comparison = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _gt_sub_kernel[grid](x, y, comparison, result, n, BLOCK=BLOCK)
        return comparison, result

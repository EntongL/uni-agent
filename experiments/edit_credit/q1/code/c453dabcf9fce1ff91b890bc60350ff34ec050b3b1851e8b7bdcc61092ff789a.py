import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(x_ptr, y_ptr, cmp_ptr, res_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    cmp = tl.cast(x > y, x.dtype)
    tl.store(cmp_ptr + offs, cmp, mask=mask)
    tl.store(res_ptr + offs, x - y, mask=mask)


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
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _gt_sub_kernel[grid](x, y, comparison, result, n, BLOCK=BLOCK)
        return comparison, result

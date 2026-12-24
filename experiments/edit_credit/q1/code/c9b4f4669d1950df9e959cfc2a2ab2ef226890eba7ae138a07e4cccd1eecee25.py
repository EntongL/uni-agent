import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sub_kernel(X, Y, Cmp, Res, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    cmp = tl.cast(x > y, Res.dtype)
    tl.store(Cmp + offs, cmp, mask=mask)
    tl.store(Res + offs, x - y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        n = x.numel()
        cmp = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        res = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(n))
        grid = (1,)
        _gt_sub_kernel[grid](x, y, cmp, res, n, BLOCK=BLOCK)
        return cmp, res

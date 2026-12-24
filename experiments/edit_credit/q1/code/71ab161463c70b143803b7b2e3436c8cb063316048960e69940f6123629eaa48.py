import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _equal_gt_kernel(a_ptr, b_ptr, equal_ptr, gt_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    equal = tl.min(tl.where(a == b, 1, 0).to(tl.int32), 0)
    gt = (a > b).to(tl.int8)
    tl.store(equal_ptr, equal)
    tl.store(gt_ptr + offs, gt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super(ModelNew, self).__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self):
        a = self.tensor1
        b = self.tensor2
        n = a.numel()
        equal_out = torch.empty((), dtype=torch.int32, device=a.device)
        gt_out = torch.empty(a.shape, dtype=torch.int8, device=a.device)
        BLOCK = 256
        grid = (1,)
        _equal_gt_kernel[grid](a, b, equal_out, gt_out, n, BLOCK=BLOCK)
        equal_result = equal_out.to(torch.bool)
        gt_result = gt_out.to(torch.bool).reshape(a.shape)
        return equal_result, gt_result

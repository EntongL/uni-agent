import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_mul_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    xv = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    mask_bool = (t1 > 0) | (t2 < 0)
    result = xv * mask_bool.to(xv.dtype)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _logical_or_mul_kernel[grid](
            x, self.tensor1, self.tensor2, out, n, BLOCK=BLOCK
        )
        return out

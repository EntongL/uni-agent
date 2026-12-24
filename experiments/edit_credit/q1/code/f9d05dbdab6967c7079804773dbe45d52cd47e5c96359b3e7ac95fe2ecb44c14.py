import torch
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(X, T1, T2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    t1 = tl.load(T1 + offsets, mask=mask)
    t2 = tl.load(T2 + offsets, mask=mask)
    mx = tl.maximum(x, t1)
    res = mx * t2
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_mul_kernel[grid](x, self.tensor1, self.tensor2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

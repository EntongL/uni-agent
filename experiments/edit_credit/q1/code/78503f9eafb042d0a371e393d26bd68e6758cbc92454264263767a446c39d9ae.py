import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_mul_kernel(X, T1, T2, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t1 = tl.load(T1 + offs, mask=mask)
    t2 = tl.load(T2 + offs, mask=mask)
    cond = (t1 > 0) | (t2 < 0)
    out = x * cond.to(tl.float32)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 256
        grid = (triton.cdiv(n, block),)
        _logical_or_mul_kernel[grid](
            x, self.tensor1, self.tensor2, out, n, BLOCK=block,
            num_warps=4,
        )
        return out

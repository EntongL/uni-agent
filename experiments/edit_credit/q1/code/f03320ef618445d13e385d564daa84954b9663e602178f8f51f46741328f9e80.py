import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, Out, K, I, BM: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BM
    offs = base + tl.arange(0, BM)
    mask = offs < (K * I)
    v = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        K, I = x.shape
        out = torch.empty_like(x)
        BM = 256
        grid = (triton.cdiv(K * I, BM),)
        _copy_kernel[grid](x, out, K, I, BM=BM)
        return out

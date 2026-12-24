import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_eq_all_kernel(X, T1, OUT,
                        N,                       # total elements (flattened), equal layouts since dim1==1
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(X + offs, mask=mask)
    t1v = tl.load(T1 + offs, mask=mask)
    cmp_bool = (xv == t1v)
    cmp_f = cmp_bool.to(tl.float32)
    # tanh via exp: tanh(a) = (e^{2a}-1)/(e^{2a}+1); use stable form through sigmoid-free math
    two_a = tl.exp(2.0 * cmp_f)
    val = (two_a - 1.0) / (two_a + 1.0)
    tl.store(OUT + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))
        self._shape1 = tuple(shape1)

    def forward(self, x):
        # x: (B, 1, H, W); tensor1: (B, 1, H, W)
        # torch.all(x == tensor1, dim=1, keepdim=True) then Tanh.
        # dim1 has size 1, so all() over it is identity; layouts coincide when flattened.
        x3 = x.contiguous()
        t1 = self.tensor1.contiguous()
        N = x3.numel()
        out = torch.empty_like(x3, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_eq_all_kernel[grid](x3, t1, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(self._shape1)

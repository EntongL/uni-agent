import torch
import triton
import triton.language as tl


@triton.jit
def _cat_kernel(X1, X2, CatOut, N1, N2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m1 = offs < N1
    v1 = tl.load(X1 + offs, mask=m1, other=0.0)
    tl.store(CatOut + offs, v1, mask=m1)
    m2 = (offs >= N1) & (offs < N1 + N2)
    v2 = tl.load(X2 + (offs - N1), mask=m2, other=0.0)
    tl.store(CatOut + offs, v2, mask=m2)


@triton.jit
def _equal_kernel(X1, X2, FlagOut, N, BLOCK: tl.constexpr):
    # Single program reduces equality over all N elements.
    acc = 1
    for base in range(0, N, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(X1 + offs, mask=mask, other=0.0)
        b = tl.load(X2 + offs, mask=mask, other=0.0)
        neq = tl.sum(tl.where(a != b, 1, 0), axis=0)
        acc = acc * (neq == 0)
    tl.store(FlagOut, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n1 = x1.numel()
        n2 = x2.numel()
        total = n1 + n2
        n = min(n1, n2)
        cat_out = torch.empty(total, dtype=x1.dtype, device=x1.device)
        flag = torch.ones(1, dtype=torch.int32, device=x1.device)
        BLOCK = 256
        _cat_kernel[(triton.cdiv(total, BLOCK),)](x1, x2, cat_out, n1, n2, BLOCK=BLOCK)
        _equal_kernel[(1,)](x1, x2, flag, n, BLOCK=BLOCK)
        equal_result = bool(flag.item())
        return equal_result, cat_out

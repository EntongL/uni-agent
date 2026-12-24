import torch
import triton
import triton.language as tl


@triton.jit
def _cat_equal_kernel(X1, X2, CatOut, FlagOut, N1, N2, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # --- cat portion: element at global index offs ---
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N1 + N2
    m1 = offs < N1
    v1 = tl.load(X1 + offs, mask=m1, other=0.0)
    tl.store(CatOut + offs, v1, mask=m1)
    m2 = (offs >= N1) & (offs < total)
    v2 = tl.load(X2 + (offs - N1), mask=m2, other=0.0)
    tl.store(CatOut + offs, v2, mask=m2)
    # --- equal portion: only program 0 reduces over all N elements ---
    if pid == 0:
        acc = 1
        for base in range(0, N, BLOCK):
            eoffs = base + tl.arange(0, BLOCK)
            emask = eoffs < N
            a = tl.load(X1 + eoffs, mask=emask, other=0.0)
            b = tl.load(X2 + eoffs, mask=emask, other=0.0)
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
        n = n1 if n1 < n2 else n2
        cat_out = torch.empty(total, dtype=x1.dtype, device=x1.device)
        flag = torch.ones(1, dtype=torch.int32, device=x1.device)
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _cat_equal_kernel[grid](x1, x2, cat_out, flag, n1, n2, n, BLOCK=BLOCK)
        equal_result = bool(flag.item())
        return equal_result, cat_out

import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(X1, X2, OUT, N1, N2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # equality check over x1
    eoffs = pid * BLOCK + tl.arange(0, BLOCK)
    emask = eoffs < N1
    a = tl.load(X1 + eoffs, mask=emask, other=0.0)
    b = tl.load(X2 + eoffs, mask=emask, other=0.0)
    tl.atomic_add(OUT, tl.sum((a != b).to(tl.int32), axis=0))
    # concatenation into x1 then x2
    coffs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N1 + N2
    cmask = coffs < total
    from1 = coffs < N1
    v1 = tl.load(X1 + coffs, mask=from1 & cmask, other=0.0)
    v2 = tl.load(X2 + (coffs - N1), mask=(~from1) & cmask, other=0.0)
    tl.store(OUT + 1 + coffs, tl.where(from1, v1, v2), mask=cmask)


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
        BLOCK = 256
        out = torch.empty(n1 + n2 + 1, dtype=torch.int32, device=x1.device)
        out[0] = 0
        grid = (triton.cdiv(n1 + n2, BLOCK),)
        _equal_cat_kernel[grid](x1, x2, out, n1, n2, BLOCK=BLOCK)
        equal_result = bool(int(out[0].item()) == 0)
        cat_result = out[1:].to(x1.dtype)
        return equal_result, cat_result

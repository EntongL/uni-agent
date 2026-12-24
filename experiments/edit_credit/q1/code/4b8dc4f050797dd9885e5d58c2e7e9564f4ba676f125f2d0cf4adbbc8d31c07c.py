import torch
import triton
import triton.language as tl


@triton.jit
def _equal_cat_kernel(X1, X2, EQUAL_OUT, CAT_OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)

    # Cat: each program writes its tile of the concatenated output.
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < 2 * N
    first = offs < N
    a = tl.load(X1 + offs, mask=first, other=0.0)
    b = tl.load(X2 + (offs - N), mask=(~first) & (offs < 2 * N), other=0.0)
    tl.store(CAT_OUT + offs, tl.where(first, a, b), mask=mask)

    # Equal: program 0 reduces the whole tensor to a single bool.
    if pid == 0:
        acc = 1
        for start in range(0, N, BLOCK):
            eoffs = start + tl.arange(0, BLOCK)
            emask = eoffs < N
            ea = tl.load(X1 + eoffs, mask=emask, other=0.0)
            eb = tl.load(X2 + eoffs, mask=emask, other=0.0)
            eq = tl.where(emask, (ea == eb).to(tl.int32), 1)
            acc = acc * tl.min(eq, 0)
        tl.store(EQUAL_OUT, tl.cast(acc, EQUAL_OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dim, cat_dim):
        super().__init__()
        self.dim = dim
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n = x1.numel()
        equal_result = torch.empty((), dtype=torch.bool, device=x1.device)
        cat_result = torch.empty(2 * n, dtype=x1.dtype, device=x1.device)

        BLOCK = 256
        _equal_cat_kernel[(triton.cdiv(2 * n, BLOCK),)](
            x1, x2, equal_result, cat_result, n, BLOCK=BLOCK
        )

        return equal_result, cat_result

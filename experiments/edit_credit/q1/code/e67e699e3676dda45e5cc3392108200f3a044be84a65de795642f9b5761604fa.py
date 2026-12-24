import torch
import triton
import triton.language as tl


@triton.jit
def _cat_equal_kernel(X1, X2, CatOut, EqOut, N, CAT_DIM, N1, N2, BLOCK: tl.constexpr):
    # Each program handles one element index along the cat dimension.
    idx = tl.program_id(0)
    # Determine which input this element comes from and the local offset.
    if idx < N1:
        local = idx
        val = tl.load(X1 + local)
        other = tl.load(X2 + local)
        is_first = 1
    else:
        local = idx - N1
        val = tl.load(X2 + local)
        other = tl.load(X1 + local)
        is_first = 0
    tl.store(CatOut + idx, val)
    # equal is per-element across the shared length N (min of both).
    if idx < N:
        eq = tl.load(X1 + idx) == tl.load(X2 + idx)
        tl.store(EqOut + idx, eq.to(tl.int8))


@triton.jit
def _cat_equal_loop_kernel(X1, X2, CatOut, EqOut, N, CAT_DIM, N1, N2, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, TOTAL, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        first = offs < N1
        local_first = tl.where(first, offs, offs - N1)
        val = tl.where(first, tl.load(X1 + local_first, mask=mask),
                       tl.load(X2 + local_first, mask=mask))
        tl.store(CatOut + offs, val, mask=mask)
        eq_mask = offs < N
        a = tl.load(X1 + offs, mask=eq_mask)
        b = tl.load(X2 + offs, mask=eq_mask)
        tl.store(EqOut + offs, (a == b).to(tl.int8), mask=eq_mask)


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
        eq_out = torch.empty(n, dtype=torch.bool, device=x1.device)
        _cat_equal_loop_kernel[(256,)](
            x1, x2, cat_out, eq_out, n, self.dim, n1, n2, total,
            BLOCK=128,
        )
        return eq_out, cat_out

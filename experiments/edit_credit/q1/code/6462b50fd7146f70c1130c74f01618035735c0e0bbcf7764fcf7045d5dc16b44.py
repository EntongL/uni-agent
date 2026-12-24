import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT,
                   n_outer, n_dim, n_inner, n_lines,
                   BLOCK: tl.constexpr):
    # Fixed grid of programs. Each program loops over "lines" (a line is the set
    # of n_dim elements along the cumsum dimension for a fixed (outer, inner)
    # pair). For a line L: outer = L // n_inner, inner = L % n_inner. Element i
    # along the dim lives at flat index ((outer * n_dim + i) * n_inner + inner).
    # We load the whole line, compute the inclusive prefix sum elementwise with
    # tl.cumsum, and store the result (minus 1, matching the reference) back to
    # the same strided positions.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)

    for L in range(pid, n_lines, tl.num_programs(0)):
        outer = L // n_inner
        inner = L % n_inner
        base = (outer * n_dim) * n_inner + inner
        mask = offs < n_dim
        ptr = base + offs * n_inner
        x = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)

        s = tl.cumsum(x, axis=0)
        s = tl.where(mask, s, 0.0)
        tl.store(OUT + ptr, (s - 1.0).to(OUT.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nd = x.dim()
        dim = self.dim % nd
        n_outer = int(torch.tensor(x.shape[:dim]).prod().item()) if dim > 0 else 1
        n_dim = int(x.shape[dim])
        n_inner = int(torch.tensor(x.shape[dim + 1:]).prod().item()) if dim + 1 < nd else 1
        out = torch.empty_like(x, dtype=self.dtype)

        numel = x.numel()
        if numel == 0:
            return out

        xf = x.reshape(numel).contiguous()
        of = out.reshape(numel)

        n_lines = n_outer * n_inner
        block = triton.next_power_of_2(max(n_dim, 1))
        _cumsum_kernel[(256,)](xf, of, n_outer, n_dim, n_inner, n_lines, BLOCK=block)
        return out

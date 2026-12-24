import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Load the whole vector (N elements) into registers and do an inclusive scan.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + pid * N + offs, mask=mask, other=0)
    vals = vals.to(Out.dtype.element_ty)
    acc = tl.cumsum(vals) - 1
    tl.store(Out + pid * N + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim != x.dim() - 1:
            x = x.movedim(self.dim, -1)
        flat = x.view(-1, x.shape[-1])
        rows = flat.shape[0]
        cols = flat.shape[-1]
        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)
        BLOCK = max(16, cols)
        while BLOCK < cols:
            BLOCK *= 2
        _cumsum_sub_kernel[(rows,)](flat, out, cols, BLOCK=BLOCK)
        return out

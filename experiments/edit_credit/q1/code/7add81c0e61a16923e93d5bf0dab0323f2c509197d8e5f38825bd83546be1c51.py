import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Load the whole row (N elements) into registers and do an inclusive scan.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(X + pid * N + offs, mask=mask, other=0)
    vals = vals.to(Out.dtype.element_ty)
    acc = tl.cumsum(vals)
    acc = acc - 1
    tl.store(Out + pid * N + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, x.shape[-1]).contiguous()
        rows = x.shape[0]
        cols = x.shape[-1]
        out = torch.empty(x.shape, dtype=self.dtype, device=x.device)
        BLOCK = 1
        while BLOCK < cols:
            BLOCK *= 2
        _cumsum_sub_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=0.0)
        acc += tl.cumsum(x, axis=0)
        tl.store(OUT + base + offs, acc - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[self.dim]
        x2 = x.reshape(-1, N)
        out = torch.empty_like(x2)
        BLOCK_SIZE = max(1, triton.next_power_of_2(N))
        _cumsum_sub_kernel[(x2.shape[0],)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)

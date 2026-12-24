import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub1_kernel(X, OUT, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0)
    c = c - 1
    tl.store(OUT + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.dim()
        d = self.dim
        if d < 0:
            d = ndim + d
        if d == 0:
            n = x.shape[0]
            x_flat = x.reshape(-1)
            out = torch.empty_like(x_flat, dtype=self.dtype)
            BLOCK = triton.next_power_of_2(max(1, n))
            _cumsum_sub1_kernel[(1,)](x_flat, out, n, BLOCK_SIZE=BLOCK)
            return out.reshape(x.shape)
        # General dim: move target dim to the front, flatten, cumsum along axis 0.
        y = torch.movedim(x, d, 0)
        n = y.shape[0]
        rest = int(torch.tensor(y.shape[1:]).prod().item()) if y.dim() > 1 else 1
        total = n * rest
        y_flat = y.reshape(-1)
        out = torch.empty(total, dtype=self.dtype)
        BLOCK = triton.next_power_of_2(max(1, total))
        _cumsum_sub1_kernel[(1,)](y_flat, out, total, BLOCK_SIZE=BLOCK)
        return out.reshape(y.shape).movedim(0, d)

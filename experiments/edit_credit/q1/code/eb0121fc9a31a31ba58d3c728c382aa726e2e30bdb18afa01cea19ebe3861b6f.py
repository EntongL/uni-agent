import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    # Elementwise add of a scalar across the whole (flattened) tensor.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(OUT + offs, x + scalar, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        _add_kernel[(1,)](x, y, N, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        # reshape back to the reference shape and sort within rows,
        # returning a tensor with the reference's shape.
        y = y.reshape(x.shape)
        vals, _ = torch.sort(y, dim=1)
        return vals

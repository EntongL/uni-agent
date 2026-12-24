import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    inclusive = tl.cumsum(x, axis=0)
    tl.store(Y + offs, inclusive - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        axis = self.dim % ndim

        # Drop the cumsum axis so the remaining dims become the batch.
        other_shape = torch.prod(torch.tensor(shape[:axis] + shape[axis + 1:]))
        other = int(other_shape)
        n = shape[axis]

        x = x.view(-1, n)
        out = torch.empty_like(x)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cumsum_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(shape)

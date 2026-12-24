import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(
    X,
    Y,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute Y = cumsum(X, dim=0) - 1 for a 1-D tensor.

    A single program loads the whole (padded) vector and performs an
    inclusive prefix scan with tl.cumsum, then subtracts 1 and stores.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    csum = tl.cumsum(x, axis=0)
    y = csum - 1.0
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 1:
            # Fallback for unexpected shapes; keep the operator correct.
            return torch.cumsum(x, dim=self.dim, dtype=self.dtype) - 1

        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x, dtype=self.dtype)

        # Power-of-two block that covers the whole tensor.
        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        _cumsum_sub_kernel[(1,)](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
